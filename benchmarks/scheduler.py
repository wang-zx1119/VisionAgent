"""Controlled scheduler holdout and queued real-model stability runs."""
import argparse
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
from fastapi.testclient import TestClient

from apps.api.main import create_app
from benchmarks.inference import stats
from scripts.verify_workflows import results
from visionagent.config import Settings
from visionagent.demo_media import demo_asset
from visionagent.models import hardware

TEMPLATE = [
    ("classify", "sample.jpg", "classify_image", {}),
    ("detect", "room.jpg", "detect_open_vocab", {"queries": ["table", "chair", "sofa", "lamp"]}),
    ("depth", "room.jpg", "estimate_depth", {}),
    ("segment", "room.jpg", "segment_instances", {"boxes": [[610, 405, 848, 712]]}),
    ("metadata", "sample.jpg", "media_metadata", {}),
]


def one(client, task, item):
    label, filename, tool, extra = item
    response = client.post("/api/sessions", json={"title": label})
    response.raise_for_status()
    base = "/api/sessions/"+response.json()["id"]
    response = client.post(base+"/media", params={"filename": filename}, content=demo_asset(filename).read_bytes())
    response.raise_for_status()
    asset = response.json()["id"]
    begin = perf_counter()
    response = client.post(base+"/tasks", json={"prompt": label, "tool": tool, "input_ids": [asset],
                                               "parameters": {"artifact_id": asset, **extra}})
    response.raise_for_status()
    route = base+"/tasks/"+response.json()["id"]
    trace = results(client.get(route+"/events").text)
    elapsed = 1000*(perf_counter()-begin)
    status = client.get(route).json()
    node = client.get(route+"/graph").json()["nodes"].get("result", {})
    payload = node.get("payload", {})
    record = payload.get("result", {})
    details = record.get("data", {})
    metrics = {key: details[key] for key in ("model", "version", "device", "backend", "precision", "inference_ms",
                                                "load_ms", "peak_vram_mb", "peak_reserved_mb", "cold", "fallback")
               if key in details}
    pending = next((row["created_at"] for row in trace if row["payload"].get("status")=="pending"), None)
    running = next((row["created_at"] for row in trace if row["payload"].get("status")=="running"), None)
    if pending and running:
        from datetime import datetime

        metrics["queue_ms"] = (datetime.fromisoformat(running)-datetime.fromisoformat(pending)).total_seconds()*1000
    verified = status["status"]=="completed" and bool(record)
    if verified and tool != "media_metadata":
        artifact = next(iter(record["artifacts"]), None)
        verified = artifact is not None and client.get(artifact["url"], headers={"Range": "bytes=0-63"}).status_code in {200,206}
    return {"index": task, "case": label, "status": status["status"], "error": status["error"], "verified": verified,
            "latency_ms": round(elapsed, 2), "stage_ms": payload.get("timings"), **metrics}


def simulate(policy, budget, pattern, rounds, concurrency, interval=0):
    with TemporaryDirectory(prefix="va-step4-scheduler-") as directory:
        cfg = Settings(data_dir=Path(directory), weights=Settings.from_env().weights,
                       device="cuda", provider_mode="test", scheduler_policy=policy, gpu_budget_mib=budget)
        app = create_app(cfg, serve_web=False)
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=concurrency) as pool:
            for i, item in enumerate(pattern):
                one(client, -i-1, item)
            before = client.get("/api/resources").json()
            rows = []
            rng = random.Random(82661)
            start = perf_counter()
            snapshots = []
            for round_index in range(rounds):
                if round_index and interval:
                    sleep(interval)
                cases = list(pattern)
                rng.shuffle(cases)
                offset = len(rows)
                batch = [pool.submit(one, client, offset+index, item) for index, item in enumerate(cases)]
                rows += [future.result() for future in batch]
                snapshot = client.get("/api/resources").json()
                memory = snapshot["memory"]
                ram = None
                try:
                    import psutil
                    ram = round(psutil.Process().memory_info().rss/2**20, 1)
                except ImportError:
                    pass
                snapshots.append({"finish_count": len(rows), "memory": memory, "process_rss_mib": ram})
            duration = perf_counter()-start
            integrity = app.state.store.query("PRAGMA integrity_check")[0]["integrity_check"]
            after = client.get("/api/resources").json()
            failures = [row for row in rows if not row["verified"]]
            times = [row["latency_ms"] for row in rows]
            return {"strategy": policy, "budget_mib": budget, "concurrency": concurrency, "rounds": rounds,
                    "finished": len(rows), "verified": len(rows)-len(failures), "dur_s": duration, "interval_s": interval,
                    "tasks_per_min": len(rows)/duration*60, "latency": stats(times),
                    "per_case": {label: stats([row["latency_ms"] for row in rows if row["case"]==label])
                                 for label in Counter(row["case"] for row in rows)},
                    "peak_allocated_mib": max((row.get("peak_vram_mb") or 0 for row in rows)),
                    "peak_reserved_mib": max((row.get("peak_reserved_mb") or 0 for row in rows)),
                    "sqlite_integrity": integrity,
                    "model_counts": {key: after["counters"][key]-value for key, value in before["counters"].items()},
                    "snapshots": snapshots, "rows": rows, "failures": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["comparison","stress"], default="comparison")
    parser.add_argument("--output", type=Path, default=Path("var/step4/scheduler.json"))
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--interval", type=float, default=0, help="Idle seconds between stress batches.")
    args = parser.parse_args()
    if not 0 <= args.interval <= 60 or (args.interval and args.mode != "stress"):
        parser.error("Choose a stress interval between 0 and 60 seconds.")
    if not 1 <= args.rounds <= 30:
        parser.error("Choose 1–30 test rounds.")
    evidence = {"schema": 1, "name": args.mode, "hardware": hardware(), "seed": 82661, "groups": []}
    matrix = ((policy, 3000, TEMPLATE, args.rounds, 1) for policy in ("no-cache", "lru", "resource-aware"))
    if args.mode == "stress":
        matrix = [("resource-aware", 2600, TEMPLATE, args.rounds, 3)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for policy, budget, pattern, rounds, concurrency in matrix:
        row = simulate(policy, budget, pattern, rounds, concurrency, args.interval)
        evidence["groups"].append(row)
        print(policy, row["verified"], row["latency"]["p50_ms"], row["model_counts"], flush=True)
        args.output.write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
