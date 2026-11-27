"""Evaluate fixed unseen-category prompts on a labeled LVIS v1 validation subset."""
import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from urllib.parse import urlparse
from zipfile import ZipFile

import httpx
import numpy as np

from benchmarks.coco_subset import COCO
from benchmarks.inference import stats
from benchmarks.mot_subset import download
from visionagent.config import Settings
from visionagent.media import open_image
from visionagent.models import Models, hardware
from visionagent.vision2d import QueryArgs, detect_candidates

ANNOTATIONS = "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip"
PROMPTS = {"coffee_maker": "coffee maker", "fire_extinguisher": "fire extinguisher",
           "helmet": "helmet", "stool": "stool"}
SEED = 82661


def prepare(archive, root):
    with ZipFile(archive) as zipped:
        raw = zipped.read("lvis_v1_val.json")
    integrity = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw)
    categories = [row for row in payload["categories"] if row["name"] in PROMPTS]
    images = sorted(payload["images"], key=lambda row: row["id"])
    rng = random.Random(SEED)
    groups = {}
    image_ids = set()
    for category in categories:
        ident = category["id"]
        positive = sorted({row["image_id"] for row in payload["annotations"] if row["category_id"] == ident})
        negative = [row["id"] for row in images if ident in row["neg_category_ids"]]
        groups[category["name"]] = {"positive": rng.sample(positive, 8), "verified_negative": rng.sample(negative, 8)}
        for cases in groups[category["name"]].values():
            image_ids.update(cases)
    images = [row for row in images if row["id"] in image_ids]
    ids = {row["id"] for row in categories}
    annotations = [row for row in payload["annotations"] if row["image_id"] in image_ids and row["category_id"] in ids]
    for image in images:
        image["neg_category_ids"] = [i for i in image["neg_category_ids"] if i in ids]
        image["not_exhaustive_category_ids"] = [i for i in image["not_exhaustive_category_ids"] if i in ids]
    filtered = {"images": images, "annotations": annotations, "categories": categories}
    (root/"subset.json").write_text(json.dumps(filtered), encoding="utf-8")
    return filtered, integrity, groups


def fetch_images(root, dataset):
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        def fetch(image):
            path = root/f"{image['id']:012}.jpg"
            if not path.is_file():
                suffix = urlparse(image["coco_url"]).path
                response = client.get(COCO+suffix)
                response.raise_for_status()
                if not response.content.startswith(b"\xff\xd8"):
                    raise ValueError(f"Image {image['id']} is not a JPEG.")
                path.write_bytes(response.content)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, dataset["images"]))


def evaluate(root, dataset, groups):
    from lvis import LVIS, LVISEval, LVISResults

    models = Models(Settings.from_env().model_copy(update={"device": "cuda"}))
    categories = {PROMPTS[row["name"]]: row["id"] for row in dataset["categories"]}
    times, rows = [], []
    try:
        for image in dataset["images"]:
            source = open_image(root/f"{image['id']:012}.jpg")
            start = perf_counter()
            result, _ = detect_candidates(models.extra, source, QueryArgs(artifact_id="0"*32,
                queries=list(categories), threshold=.05), "grounding-dino")
            times.append((perf_counter()-start)*1000)
            for box in result.detections:
                if box.label in categories:
                    x1, y1, x2, y2 = box.box
                    rows.append({"image_id": image["id"], "category_id": categories[box.label],
                                 "bbox": [x1, y1, x2-x1, y2-y1], "score": box.confidence})
    finally:
        models.extra.unload()
        models.unload()
    (root/"predictions.json").write_text(json.dumps(rows), encoding="utf-8")
    gt = LVIS(str(root/"subset.json"))
    evaluator = LVISEval(gt, LVISResults(gt, rows), "bbox")
    # LVIS 0.5.3 uses the NumPy alias removed after 1.23. Keep the compatibility shim in this evaluator only.
    with patch.object(np, "float", np.float64, create=True):
        evaluator.run()
    results = {key: float(value) for key, value in evaluator.get_results().items()}
    tag_names = {row["name"]: row["id"] for row in dataset["categories"]}
    predicted = {(row["category_id"], row["image_id"]) for row in rows if row["score"] >= .30}
    empties = {tag: sum((tag_names[tag], image) not in predicted for image in group["verified_negative"])
               for tag, group in groups.items()}
    return {"quality": results, "legal_empty_at_0_30": empties, "predictions": len(rows),
            "latency": stats(times), "device": result.device, "model": result.version}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("var/step4/lvis"))
    parser.add_argument("--archive", type=Path, default=Path("var/step4/data/lvis_v1_val.json.zip"))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    download(ANNOTATIONS, args.archive, 80*2**20)
    dataset, digest, groups = prepare(args.archive, args.root)
    fetch_images(args.root, dataset)
    result = {"schema": 1, "name": "LVIS v1 validation prompt subset", "case_count": len(dataset["images"]),
              "annotation_url": ANNOTATIONS, "annotation_sha256": digest, "seed": SEED, "prompts": PROMPTS,
              "selected_groups": groups, "hardware": hardware(), **evaluate(args.root, dataset, groups)}
    (args.root/"results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print({key: result[key] for key in ("case_count", "quality", "legal_empty_at_0_30")})


if __name__ == "__main__":
    main()
