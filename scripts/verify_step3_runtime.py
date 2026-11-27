"""Verify ONNX integration through Studio tools and report cache behavior with real weights."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fastapi.testclient import TestClient

from apps.api.main import create_app
from scripts.verify_workflows import results
from visionagent.config import Settings
from visionagent.demo_media import demo_asset


def run(client, base, asset, tool, **parameters):
    response = client.post(base+"/tasks", json={
        "prompt": "Verify "+tool, "tool": tool, "input_ids": [asset],
        "parameters": {"artifact_id": asset, **parameters},
    })
    response.raise_for_status()
    route = base+"/tasks/"+response.json()["id"]
    trace = results(client.get(route+"/events").text)
    state = client.get(route).json()
    if state["status"] != "completed":
        raise ValueError(state["error"])
    return next(event["payload"]["result"] for event in trace if event["type"] == "tool_result")


def upload(client, name):
    session = client.post("/api/sessions", json={"title": "Runtime verification"}).json()
    base = f"/api/sessions/{session['id']}"
    response = client.post(base+"/media", params={"filename": name}, content=demo_asset(name).read_bytes())
    response.raise_for_status()
    return base, response.json()["id"]


def main():
    with TemporaryDirectory(prefix="va-step3-runtime-") as directory:
        cfg = Settings(data_dir=Path(directory), provider_mode="test", device="cpu", onnx_cpu=True)
        with TestClient(create_app(cfg, serve_web=False)) as client:
            room, photo = upload(client, "room.jpg")
            classification = run(client, room, photo, "classify_image")
            depth = run(client, room, photo, "estimate_depth")
            assert classification["data"]["backend"] == depth["data"]["backend"] == "onnx-cpu"
            cfg.onnx_cpu = False
            torch_class = run(client, room, photo, "classify_image")
            torch_depth = run(client, room, photo, "estimate_depth")
            onnx_labels = [row["label"] for row in classification["data"]["predictions"]]
            assert onnx_labels == [row["label"] for row in torch_class["data"]["predictions"]]
            field = client.get(next(row["url"] for row in depth["artifacts"] if row["kind"] == "depth_data")).content
            baseline = client.get(next(row["url"] for row in torch_depth["artifacts"] if row["kind"] == "depth_data")).content
            from io import BytesIO

            with np.load(BytesIO(field), allow_pickle=False) as left, np.load(BytesIO(baseline), allow_pickle=False) as right:
                np.testing.assert_allclose(left["depth"], right["depth"], atol=0.006, rtol=0.005)
                mae = float(np.mean(np.abs(left["depth"] - right["depth"])))
            cfg.device = "auto"
            base, snapshot = upload(client, "sample.jpg")
            detection = run(client, base, snapshot, "detect_objects")
            box = detection["data"]["detections"][0]["box"]
            first = run(client, base, snapshot, "segment_instances", boxes=[box])
            second = run(client, base, snapshot, "segment_instances", boxes=[[box[0]+1, *box[1:]]])
            assert first["data"]["sam_image_cache_hit"] is False
            assert second["data"]["sam_image_cache_hit"] is True
            evidence = {
                "classification_backend": classification["data"]["backend"], "top5": onnx_labels,
                "depth_backend": depth["data"]["backend"], "depth_field_mae": mae,
                "sam_inferences": [{key: row["data"][key] for key in
                                  ("model", "version", "device", "inference_ms", "sam_image_cache_hit")}
                                   for row in [first, second]],
            }
            Path("var/step3-runtime-parity.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
            print(json.dumps(evidence, ensure_ascii=False))


if __name__ == "__main__":
    main()
