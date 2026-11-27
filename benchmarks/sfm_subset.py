"""Run VisionAgent's sparse SfM on a second fixed, real COLMAP sample."""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import httpx
from fastapi.testclient import TestClient
from PIL import Image, ImageOps

from apps.api.main import create_app
from benchmarks.coco_subset import RemoteZip
from visionagent.config import Settings
from visionagent.models import hardware

SOURCE = "https://github.com/colmap/colmap/releases/download/3.11.1/south-building.zip"
VIEWS = [f"P1180{i}.JPG" for i in (141, 142, 143, 144, 145)]


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=90) as client, ZipFile(RemoteZip(client, SOURCE)) as archive:
        views = {}
        for name in VIEWS:
            member = archive.getinfo("south-building/images/"+name)
            if member.file_size > 20*2**20:
                raise ValueError("COLMAP image exceeds the expected size limit.")
            raw = archive.read(member)
            with Image.open(BytesIO(raw)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((1400, 1400))
                image.save(root/name, quality=93)
            views[name] = hashlib.sha256(raw).hexdigest()
    return views


def run(root):
    with TemporaryDirectory(prefix="visionagent-sfm-") as temp:
        cfg = Settings(data_dir=Path(temp), device="cpu", provider_mode="test")
        with TestClient(create_app(cfg, serve_web=False)) as client:
            session = client.post("/api/sessions", json={"title": "South Building local evaluation"})
            base = "/api/sessions/"+session.raise_for_status().json()["id"]
            items = [client.post(base+"/media", params={"filename": name}, content=(root/name).read_bytes())
                     for name in VIEWS]
            ids = [item.raise_for_status().json()["id"] for item in items]
            start = perf_counter()
            submit = client.post(base+"/tasks", json={"prompt": "Reconstruct these five overlapping views",
                "input_ids": ids, "tool": "reconstruct_scene", "parameters":
                {"artifact_id": ids[0], "image_ids": ids[1:], "max_image_size": 1400}})
            route = base+"/tasks/"+submit.raise_for_status().json()["id"]
            client.get(route+"/events").raise_for_status()
            duration = perf_counter()-start
            state = client.get(route).raise_for_status().json()
            if state["status"] != "completed":
                return {"status": state["status"], "error": state["error"], "elapsed_s": duration}
            node = client.get(route+"/graph").raise_for_status().json()["nodes"]["result"]
            result = node["payload"]["result"]
            cloud = next(row for row in result["artifacts"] if row["kind"]=="point_cloud")
            response = client.get(cloud["url"], headers={"Range": "bytes=0-31"}).raise_for_status()
            evidence = {key: result["data"][key] for key in (
                "device", "model", "version", "registered_images", "supplied_images", "point_count",
                "reprojection_error_pixels", "scale")}
            return {**evidence, "elapsed_s": duration, "ply_header_valid": response.content.startswith(b"ply"),
                    "status": state["status"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("var/step4/sfm"))
    args = parser.parse_args()
    views = prepare(args.root)
    result = {"schema": 1, "name": "COLMAP South Building five-view subset", "dataset_url": SOURCE,
              "source_sha256": views, "hardware": hardware(), **run(args.root)}
    (args.root/"results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result))
    if result["status"] != "completed" or not result.get("ply_header_valid"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
