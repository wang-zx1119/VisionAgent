"""Evaluate VisionAgent's shipped tracker on a fixed, labeled MOT17 clip."""
import argparse
import configparser
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import cv2
import httpx
import numpy as np
from fastapi.testclient import TestClient

from apps.api.main import create_app
from visionagent.config import Settings
from visionagent.models import hardware

SEQUENCE = "MOT17-05-DPM"
VIDEO = f"https://motchallenge.net/sequenceVideos/{SEQUENCE}-raw.mp4"
LABELS = "https://motchallenge.net/data/MOT17Labels.zip"
ORIGINAL_FPS = 14
FRAME_COUNT = 120


def download(url, path, limit):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".part")
    size = 0
    with httpx.stream("GET", url, timeout=90, follow_redirects=True) as response, temp.open("wb") as stream:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            size += len(chunk)
            if size > limit:
                raise ValueError("Official dataset member exceeds the download limit.")
            stream.write(chunk)
    temp.replace(path)


def run_tracker(video):
    with TemporaryDirectory(prefix="visionagent-mot-") as temp:
        cfg = Settings(data_dir=Path(temp), weights=Settings.from_env().weights, device="cuda", provider_mode="test")
        with TestClient(create_app(cfg, serve_web=False)) as client:
            session = client.post("/api/sessions", json={"title": "MOT17 local evaluation"}).raise_for_status().json()
            base = "/api/sessions/"+session["id"]
            media = client.post(base+"/media", params={"filename": video.name}, content=video.read_bytes())
            item = media.raise_for_status().json()
            start = perf_counter()
            task = client.post(base+"/tasks", json={"prompt": "Track pedestrians", "input_ids": [item["id"]],
                "tool": "track_video", "parameters": {"artifact_id": item["id"], "labels": ["person"],
                "fps": ORIGINAL_FPS, "end": (FRAME_COUNT-0.25)/ORIGINAL_FPS, "threshold": .25}})
            route = base+"/tasks/"+task.raise_for_status().json()["id"]
            client.get(route+"/events").raise_for_status()
            duration = perf_counter()-start
            state = client.get(route).raise_for_status().json()
            if state["status"] != "completed":
                raise RuntimeError(state.get("error") or state["status"])
            node = client.get(route+"/graph").raise_for_status().json()["nodes"]["result"]
            result = node["payload"]["result"]
            tracks = next(row for row in result["artifacts"] if row["kind"] == "tracks_data")
            return client.get(tracks["url"]).raise_for_status().json(), duration


def evaluate(root, labels, tracking):
    import trackeval

    with ZipFile(labels) as archive:
        prefix = "train/"+SEQUENCE
        config = configparser.ConfigParser()
        config.read_string(archive.read(prefix+"/seqinfo.ini").decode("utf-8"))
        raw_gt = archive.read(prefix+"/gt/gt.txt")
    truth = root/"gt"/SEQUENCE/"gt"/"gt.txt"
    truth.parent.mkdir(parents=True, exist_ok=True)
    truth.write_text("\n".join(row for row in raw_gt.decode().splitlines()
                                if int(row.split(",", 1)[0]) <= FRAME_COUNT)+"\n", encoding="utf-8")
    tracker = root/"predictions"/"visionagent"/"data"/(SEQUENCE+".txt")
    tracker.parent.mkdir(parents=True, exist_ok=True)
    with tracker.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        for path in tracking["trajectories"]:
            for obs in path["observations"]:
                x1, y1, x2, y2 = obs["box"]
                writer.writerow([obs["frame"]+1, path["track_id"], x1+1, y1+1, x2-x1, y2-y1, 1, -1, -1, -1])
    dataset = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(root/"gt"), "TRACKERS_FOLDER": str(root/"predictions"),
        "TRACKERS_TO_EVAL": ["visionagent"], "SKIP_SPLIT_FOL": True, "SEQ_INFO": {SEQUENCE: FRAME_COUNT},
        "PRINT_CONFIG": False,
    })
    data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data("visionagent", SEQUENCE), "pedestrian")
    hota = trackeval.metrics.HOTA({"PRINT_CONFIG": False}).eval_sequence(data)
    identity = trackeval.metrics.Identity({"PRINT_CONFIG": False}).eval_sequence(data)
    clear = trackeval.metrics.CLEAR({"PRINT_CONFIG": False}).eval_sequence(data)
    mae = np.mean([abs(len(first)-len(second)) for first, second in zip(data["gt_ids"], data["tracker_ids"])])
    return {"hota": float(np.mean(hota["HOTA"])), "idf1": float(identity["IDF1"]), "mota": float(clear["MOTA"]),
            "id_switches": int(clear["IDSW"]), "pedestrian_count_mae_per_frame": float(mae),
            "ground_truth_ids": int(data["num_gt_ids"]), "scored_tracker_ids": int(data["num_tracker_ids"]),
            "ground_truth_sha256": hashlib.sha256(raw_gt).hexdigest(), "evaluator": f"TrackEval {trackeval.__version__}",
            "original_frames": config["Sequence"].getint("seqLength")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=Path("var/step4/data"))
    parser.add_argument("--root", type=Path, default=Path("var/step4/mot"))
    args = parser.parse_args()
    video = args.downloads/Path(VIDEO).name
    labels = args.downloads/Path(LABELS).name
    download(VIDEO, video, 32*2**20)
    download(LABELS, labels, 24*2**20)
    capture = cv2.VideoCapture(str(video))
    try:
        shape = tuple(int(capture.get(prop)) for prop in (
            cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if shape != (14, 837, 640, 480):
            raise ValueError(f"MOT media differs from its expected indexing: {shape}.")
    finally:
        capture.release()
    tracks, duration = run_tracker(video)
    if len(tracks["occupancy"]) != FRAME_COUNT:
        raise RuntimeError("Tracker did not process every evaluation frame.")
    evidence = {"schema": 1, "name": "MOT17-05-DPM labeled prefix", "frames": [1, FRAME_COUNT],
                "case_count": FRAME_COUNT, "source_fps": ORIGINAL_FPS, "video_url": VIDEO, "labels_url": LABELS,
                "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(), "hardware": hardware(),
                "track_pipeline_fps": FRAME_COUNT/duration, "elapsed_s": duration, "device": tracks["device"],
                "detector": tracks["detector"], "tracker": tracks["tracking_model"],
                "application_line_crossings": tracks["crossings"], **evaluate(args.root, labels, tracks)}
    (args.root/"results.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
