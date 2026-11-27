"""Score the MVTec AD bottle subset for local, noncommercial evaluation."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, sleep

import cv2
import httpx
import numpy as np
from scipy.stats import rankdata

from visionagent.config import Settings
from visionagent.industrial import features, nearest
from visionagent.media import open_image
from visionagent.models import Models, hardware

SOURCE = "https://huggingface.co/datasets/foersben/mvtec-ad"
REVISION = "c75b39616f84db43677bcc8228caaafaf5096d7f"
DEFECTS = ("broken_large", "broken_small", "contamination")


def paths():
    def numbered(folder, count, offset=0, suffix=""):
        return [f"bottle/{folder}/{index:03d}{suffix}.png" for index in range(offset, offset+count)]
    train = numbered("train/good", 8)
    validation = numbered("train/good", 8, 8)
    good = numbered("test/good", 8)
    bad = [path for category in DEFECTS for path in numbered("test/"+category, 8)]
    masks = [path.replace("/test/", "/ground_truth/").replace(".png", "_mask.png") for path in bad]
    return train, validation, good, bad, masks


def prepare(root, files):
    with httpx.Client(follow_redirects=True, timeout=90) as client:
        def download(name):
            path = root/name
            if path.is_file():
                return
            for attempt in range(4):
                try:
                    response = client.get(f"{SOURCE}/resolve/{REVISION}/{name}")
                    response.raise_for_status()
                    break
                except httpx.TransportError:
                    if attempt == 3:
                        raise
                    sleep(2**attempt)
            if not response.content.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"Invalid public fixture format: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(download, files))


def auc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    positive, negative = labels.sum(), (~labels).sum()
    return float((rankdata(scores)[labels].sum()-positive*(positive+1)/2)/(positive*negative))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("var/step4/mvtec"))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    train, validation, good, bad, masks = paths()
    prepare(args.root, [*train,*validation,*good,*bad,*masks])
    if args.prepare_only:
        return
    cfg = Settings.from_env().model_copy(update={"device":"cuda","scheduler_policy":"lru"})
    models = Models(cfg)
    source = lambda name: open_image(args.root/name)
    (normal, shape), build = features(models.extra, [source(name) for name in train])
    reference = normal.reshape(-1, normal.shape[-1])

    def run(name):
        started = perf_counter()
        (vectors, _), metric = features(models.extra, [source(name)])
        grid = nearest(vectors[0], reference).reshape(shape)
        return grid, metric, (perf_counter()-started)*1000

    threshold = float(np.quantile([np.max(run(name)[0]) for name in validation], 0.95))
    scored, dense_scores, dense_labels = [], [], []
    for index, name in enumerate([*good,*bad]):
        grid, metric, timing = run(name)
        has_defect = index >= len(good)
        score = float(grid.max())
        heat = cv2.resize(grid, (256,256), interpolation=cv2.INTER_LINEAR)
        if has_defect:
            mask = source(masks[index-len(good)]).convert("L")
            labels = cv2.resize(np.asarray(mask), (256,256), interpolation=cv2.INTER_NEAREST)>0
        else:
            labels = np.zeros((256,256), dtype=bool)
        dense_labels.append(labels.ravel())
        dense_scores.append(heat.ravel())
        prediction = heat>=threshold
        intersection = np.count_nonzero(prediction & labels)
        union = np.count_nonzero(prediction | labels)
        scored.append({"file": name,"label": has_defect,"predicted": score>=threshold, "score":score,
                       "mask_iou": float(intersection/max(union,1)) if has_defect else None,
                       "elapsed_ms": round(timing,2), "inference_ms": metric["inference_ms"]})
    tp = sum(row["label"] and row["predicted"] for row in scored)
    fp = sum(not row["label"] and row["predicted"] for row in scored)
    fn = sum(row["label"] and not row["predicted"] for row in scored)
    result = {"schema":1,"source":SOURCE,"revision":REVISION,"category":"bottle","hardware":hardware(),
              "train":train,"validation":validation,"test_count":len(scored),"threshold":threshold,
              "threshold_rule":"95th percentile of image maxima on held-out normal train images",
              "image_auroc":auc([row["label"] for row in scored],[row["score"] for row in scored]),
              "pixel_auroc":auc(np.concatenate(dense_labels),np.concatenate(dense_scores)),
              "precision":tp/max(tp+fp,1),"recall":tp/max(tp+fn,1),"f1":2*tp/max(2*tp+fp+fn,1),
              "mean_defect_iou":float(np.mean([row["mask_iou"] for row in scored if row["label"]])),
              "model":"MobileNetV3 small patch bank","model_version":build["version"],"rows":scored}
    (args.root/"results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print({key: result[key] for key in ("test_count","image_auroc","pixel_auroc","f1","mean_defect_iou")})
    models.extra.unload()


if __name__ == "__main__":
    main()
