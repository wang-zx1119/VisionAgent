"""COCOeval mask AP for SAM2 prompted by detector proposals on 24 fixed images."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from apps.api.main import create_app
from benchmarks.coco_subset import prepare
from scripts.verify_workflows import results
from visionagent.config import Settings


def task(client, session, asset, tool, **params):
    request = client.post(session+"/tasks", json={"prompt": tool, "input_ids": [asset, *params.values()],
                                                  "tool": tool, "parameters": {"artifact_id": asset, **params}})
    request.raise_for_status()
    route = session+"/tasks/"+request.json()["id"]
    response = client.get(route+"/events")
    response.raise_for_status()
    return next((row["payload"]["result"] for row in results(response.text) if row["type"]=="tool_result"), None)


def main():
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from pycocotools.mask import frPyObjects

    root = Path("var/step4/coco")
    dataset, manifest = prepare(root, 24, 3391)
    reference = COCO()
    reference.dataset = dataset
    reference.createIndex()
    names = {category["name"]: category["id"] for category in dataset["categories"]}
    predictions = []
    empty, failures = [], []
    with TemporaryDirectory(prefix="visionagent-coco-seg-") as directory:
        cfg = Settings(data_dir=Path(directory), provider_mode="test", device="cuda", scheduler_policy="resource-aware")
        with TestClient(create_app(cfg, serve_web=False)) as client:
            for photo in dataset["images"]:
                created = client.post("/api/sessions", json={"title": "COCO "+str(photo["id"])})
                created.raise_for_status()
                session = "/api/sessions/"+created.json()["id"]
                uploaded = client.post(session+"/media", params={"filename": photo["file_name"]},
                                       content=(root/photo["file_name"]).read_bytes())
                uploaded.raise_for_status()
                asset = uploaded.json()["id"]
                detections = task(client, session, asset, "detect_objects")
                if detections is None:
                    failures.append(photo["id"])
                    continue
                if not detections["data"]["detections"]:
                    empty.append(photo["id"])
                    continue
                contract = next(row for row in detections["artifacts"] if row["kind"]=="detections_data")
                masks = task(client, session, asset, "segment_instances", detections_id=contract["id"])
                if masks is None:
                    failures.append(photo["id"])
                    continue
                details = next(row for row in masks["artifacts"] if row["kind"]=="instances_data")
                record = client.get(details["url"])
                record.raise_for_status()
                for row in record.json()["instances"]:
                    if not row["area_pixels"] or row["label"] not in names:
                        continue
                    index = row["instance_id"]-1
                    rle = frPyObjects(row["segmentation"], photo["height"], photo["width"])
                    rle["counts"] = rle["counts"].decode("ascii")
                    predictions.append({"image_id": photo["id"], "category_id": names[row["label"]],
                                        "segmentation": rle, "score": detections["data"]["detections"][index]["confidence"]})
    (root/"predictions-masks.json").write_text(json.dumps(predictions), encoding="utf-8")
    metric = COCOeval(reference, reference.loadRes(predictions), "segm")
    metric.params.imgIds = manifest["image_ids"]
    metric.evaluate()
    metric.accumulate()
    metric.summarize()
    evidence = {"schema":1,"case_count": len(dataset["images"]), "dataset": manifest, "mask_ap": float(metric.stats[0]),
                "mask_ap50": float(metric.stats[1]), "predictor": "SSDLite COCO boxes → SAM 2.1 Hiera Tiny",
                "empty": empty, "failures": failures, "predictions": len(predictions)}
    print(evidence, flush=True)
    (root/"masks.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
