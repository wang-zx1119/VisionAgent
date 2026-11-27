"""Compare cache policies and profiles with identical local media and fresh session artifacts."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from fastapi.testclient import TestClient

from apps.api.main import create_app
from scripts.verify_workflows import results
from visionagent.config import Settings
from visionagent.demo_media import DEMO_FILES, demo_asset
from visionagent.models import hardware


def task(client, demo, profile):
    session = client.post("/api/sessions", json={"title": f"Bench {demo}"}).json()
    route = f"/api/sessions/{session['id']}"
    media = []
    for name in DEMO_FILES[demo]:
        response = client.post(route+"/media", params={"filename": name}, content=demo_asset(name).read_bytes())
        response.raise_for_status()
        media.append(response.json()["id"])
    start = perf_counter()
    response = client.post(route+"/tasks", json={"prompt": demo, "demo": demo, "profile": profile, "input_ids": media})
    response.raise_for_status()
    route += "/tasks/"+response.json()["id"]
    trace = results(client.get(route+"/events").text)
    wall_ms = round((perf_counter()-start)*1000, 2)
    status = client.get(route).json()
    tools = []
    for event in trace:
        if event["type"] != "tool_result":
            continue
        evidence = event["payload"]
        data = evidence["result"]["data"]
        fields = ("model", "version", "device", "inference_ms", "load_ms", "precision", "cold", "profile",
                  "peak_vram_mb", "peak_reserved_mb", "fallback", "sam_image_cache_hit", "counts",
                  "total", "point_count", "relations", "anomalies")
        stats = {field: data[field] for field in fields if field in data}
        if "objects" in data:
            stats["nearest_objects"] = [row["label"] for row in sorted(data["objects"], key=lambda item: -item["depth"]["median"])]
        if "instances" in data:
            stats["mask_area"] = [row["area_pixels"] for row in data["instances"]]
        tools.append({"tool": evidence["name"], "elapsed_ms": evidence["elapsed_ms"], **stats})
    return {"demo": demo, "profile": profile, "wall_ms": wall_ms, "status": status["status"],
            "error": status["error"], "tools": tools}


def run_case(policy, profile, repeats, budget, demos):
    with TemporaryDirectory(prefix="va-step3-bench-") as directory:
        settings = Settings(data_dir=Path(directory), provider_mode="test", device="auto",
                            gpu_budget_mib=budget, scheduler_policy=policy)
        api = create_app(settings, serve_web=False)
        with TestClient(api) as client:
            initial = client.get("/api/resources").json()
            warmups = [task(client, demo, profile) for demo in demos]
            before = client.get("/api/resources").json()
            trials = [task(client, demo, profile) for _ in range(repeats) for demo in demos]
            after = client.get("/api/resources").json()
    summary = {}
    for demo in demos:
        times = [row["wall_ms"] for row in trials if row["demo"] == demo and row["status"] == "completed"]
        summary[demo] = {"completed": len(times), "p50_ms": round(float(np.percentile(times, 50)), 2) if times else None,
                         "p95_ms": round(float(np.percentile(times, 95)), 2) if times else None}
    return {"policy": policy, "profile": profile, "gpu_budget_mib": budget, "warmup": warmups, "runs": trials,
            "summary": summary, "device_before": initial["memory"], "device_after": after["memory"],
            "cache_delta": {key: after["counters"][key]-before["counters"][key] for key in before["counters"]},
            "decisions": [event for event in after["events"] if event["at_ms"] >
                          (before["events"][-1]["at_ms"] if before["events"] else 0)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--experiment", choices=("all", "policies", "profiles"), default="all")
    parser.add_argument("--output", type=Path, default=Path("var/step3-scheduler.json"))
    args = parser.parse_args()
    if not 2 <= args.repeats <= 10:
        parser.error("Choose 2–10 repetitions.")
    demos = ("room", "inspection")
    if any(demo_asset(name) is None for demo in demos for name in DEMO_FILES[demo]):
        parser.error("Install the room and inspection fixtures first.")
    evidence = {"environment": hardware(), "repeats": args.repeats, "cases": []}
    cases = []
    if args.experiment != "profiles":
        cases.extend((policy, "balanced", demos) for policy in ("no-cache", "lru", "resource-aware"))
    if args.experiment != "policies":
        cases.extend(("resource-aware", profile, ("room",)) for profile in ("fast", "balanced", "precise"))
    for policy, profile, selected in cases:
        case = run_case(policy, profile, args.repeats, args.budget, selected)
        evidence["cases"].append(case)
        args.output.write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
        print(policy, profile, case["summary"], case["cache_delta"], flush=True)
    if any(row["status"] != "completed" for case in evidence["cases"] for row in case["runs"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
