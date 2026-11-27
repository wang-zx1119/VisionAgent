"""Reproduce a local COCO validation subset with official COCOeval."""
import argparse
import hashlib
import io
import json
import random
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from visionagent.config import Settings
from visionagent.contracts import DetectArgs
from visionagent.media import open_image
from visionagent.models import Models, hardware
from visionagent.scheduler import inference_profile
from visionagent.vision2d import QueryArgs, detect_candidates

COCO = "https://s3.amazonaws.com/images.cocodataset.org"
ANNOTATIONS = f"{COCO}/annotations/annotations_trainval2017.zip"
IMAGE_NAMES = ("person", "cat", "dog", "chair", "bottle", "bicycle", "car", "cup")


class RemoteZip(io.RawIOBase):
    """Fetch central directory and selected members of the official archive via HTTP ranges."""

    def __init__(self, client, url):
        self.client, self.url = client, url
        response = client.head(url)
        response.raise_for_status()
        self.length = int(response.headers["content-length"])
        self.cursor = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_END:
            offset += self.length
        elif whence == io.SEEK_CUR:
            offset += self.cursor
        if offset < 0:
            raise OSError("Negative archive offset.")
        self.cursor = offset
        return offset

    def tell(self):
        return self.cursor

    def read(self, size=-1):
        remaining = max(0, self.length-self.cursor)
        length = min(size, remaining) if size >= 0 else remaining
        if not length:
            return b""
        if length > 48*1024**2:
            raise OSError("Archive requests are limited to validation members.")
        end = self.cursor+length-1
        # Pin the byte interval in the URL as well to avoid shared HTTP caches reusing a different range.
        headers = {"Range": f"bytes={self.cursor}-{end}", "Cache-Control": "no-cache"}
        with self.client.stream("GET", self.url, params={"part": f"{self.cursor}-{end}"}, headers=headers) as response:
            expected = f"bytes {self.cursor}-{end}/{self.length}"
            if response.status_code != 206 or response.headers.get("content-range") != expected:
                raise OSError(f"Archive range was rejected: HTTP {response.status_code}.")
            result = response.read()
        if len(result) != length:
            raise OSError("Incomplete archive range.")
        self.cursor += length
        return result


def prepare(root, size, seed):
    root.mkdir(parents=True, exist_ok=True)
    labels_path = root/"instances_val2017.json"
    with httpx.Client(timeout=120, follow_redirects=True, limits=httpx.Limits(max_connections=8)) as client:
        if not labels_path.is_file():
            archive_path = root/"annotations.zip"
            source = archive_path if zipfile.is_zipfile(archive_path) else RemoteZip(client, ANNOTATIONS)
            with zipfile.ZipFile(source) as archive:
                labels_path.write_bytes(archive.read("annotations/instances_val2017.json"))
        raw = labels_path.read_bytes()
        payload = json.loads(raw)
        eligible = sorted(payload["images"], key=lambda item: item["id"])
        photos = sorted(random.Random(seed).sample(eligible, size), key=lambda item: item["id"])

        def download(photo):
            path = root/photo["file_name"]
            if not path.is_file():
                response = client.get(f"{COCO}/val2017/{photo['file_name']}")
                response.raise_for_status()
                image = response.content
                if not image.startswith(b"\xff\xd8"):
                    raise ValueError("Invalid COCO JPEG.")
                path.write_bytes(image)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(download, photos))
    ids = {image["id"] for image in photos}
    selected = [ann for ann in payload["annotations"] if ann["image_id"] in ids]
    manifest = {"source": ANNOTATIONS, "split": "val2017", "seed": seed, "size": size,
                "annotation_sha256": hashlib.sha256(raw).hexdigest(), "image_ids": sorted(ids),
                "category_distribution": dict(Counter(ann["category_id"] for ann in selected if not ann["iscrowd"]))}
    return {"images": photos, "annotations": selected, "categories": payload["categories"], "info": payload.get("info", {})}, manifest


def evaluate(root, dataset, rows, category_ids):
    from pycocotools.coco import COCO as CocoAPI
    from pycocotools.cocoeval import COCOeval

    reference = CocoAPI()
    reference.dataset = dataset
    reference.createIndex()
    analyzer = COCOeval(reference, reference.loadRes(rows), "bbox")
    analyzer.params.imgIds = [item["id"] for item in dataset["images"]]
    analyzer.params.catIds = category_ids
    analyzer.evaluate()
    analyzer.accumulate()
    analyzer.summarize()
    threshold = .30
    counts = Counter((item["image_id"], item["category_id"]) for item in rows if item["score"] >= threshold)
    truth = Counter((ann["image_id"], ann["category_id"]) for ann in dataset["annotations"]
                    if not ann["iscrowd"] and ann["category_id"] in category_ids)
    errors = [abs(counts[key]-truth[key]) for key in counts.keys() | truth.keys()]
    return {"bbox_ap": float(analyzer.stats[0]), "bbox_ap50": float(analyzer.stats[1]),
            "average_recall_at_100": float(analyzer.stats[8]), "count_threshold": threshold,
            "count_mae_per_image": float(sum(errors)/len(dataset["images"])),
            "detections": len(rows)}


def run(root, dataset, mode, profiles):
    cfg = Settings.from_env().model_copy(update={"device": mode, "scheduler_policy": "lru"})
    models = Models(cfg)
    names = {category["name"]: category["id"] for category in dataset["categories"]}
    evidence = {}
    for profile in profiles:
        detections = []
        times = []
        for photo in dataset["images"]:
            image = open_image(root/photo["file_name"])
            start = perf_counter()
            if profile == "ssdlite":
                result = models.predict(image, DetectArgs(artifact_id="0"*32, threshold=.05, max_detections=100))
            else:
                with inference_profile(profile):
                    result, _ = detect_candidates(models.extra, image,
                        QueryArgs(artifact_id="0"*32, queries=list(IMAGE_NAMES), threshold=.05), "grounding-dino")
            times.append((perf_counter()-start)*1000)
            category_set = names if profile == "ssdlite" else {name: names[name] for name in IMAGE_NAMES}
            for detection in result.detections:
                if detection.label not in category_set:
                    continue
                x1, y1, x2, y2 = detection.box
                detections.append({"image_id": photo["id"], "category_id": names[detection.label],
                                   "bbox": [x1, y1, x2-x1, y2-y1], "score": detection.confidence})
        metrics = evaluate(root, dataset, detections, sorted(category_set.values()))
        evidence[profile] = {**metrics, "category_names": sorted(category_set), "input_count": len(times),
                             "p50_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
                             "device": result.device, "version": result.version}
        (root/f"predictions-{profile}.json").write_text(json.dumps(detections), encoding="utf-8")
    models.extra.unload()
    models.unload()
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("var/step4/coco"))
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=82661)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--profiles", nargs="+", choices=("ssdlite", "fast", "balanced", "precise"),
                        default=["ssdlite", "fast", "balanced", "precise"])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.size <= 200:
        parser.error("Choose 1–200 validation images.")
    data, manifest = prepare(args.root, args.size, args.seed)
    (args.root/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    if not args.prepare_only:
        evidence = {"schema": 1, "name": "COCO val2017 local subset", "dataset": manifest,
                    "hardware": hardware(), "variants": run(args.root, data, args.device, args.profiles)}
        (args.root/"results.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
