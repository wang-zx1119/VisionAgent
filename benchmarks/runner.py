"""Run pinned VisionAgent cases and score actual tool results and artifacts."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from scripts.verify_workflows import results
from visionagent.demo_media import demo_asset
from visionagent.plans import output

MANIFEST = Path(__file__).parent/"cases/visionagent-v1.json"
DETECT = {"detect_objects", "detect_open_vocab", "detect_rt_detr"}
PILOT_FIXED = {"geo-nearest": "nearest", "seg-both": "objects", "geo-sfm": "sfm", "data-inspect": "inspection",
               "data-coco": "dataset", "data-parallel": "dataset", "video-track": "traffic", "video-windows": "traffic"}


def fixed(case, inputs):
    identity = case["id"]
    first, *rest = inputs

    def node(name, tool, **parameters):
        return {"id": name, "tool": tool, "parameters": parameters}

    def workflow(*nodes):
        return {"plan": {"goal": case["instruction"], "nodes": list(nodes)}}

    if identity in PILOT_FIXED:
        return {"demo": PILOT_FIXED[identity]}
    if identity == "image-geometry":
        return workflow(node("dimensions", "media_metadata", artifact_id=first),
                        node("preview", "transform_image", artifact_id=first, width=384))
    if identity == "seg-cat":
        return workflow(node("locate", "detect_objects", artifact_id=first, labels=["cat"]),
                        node("mask", "segment_instances", artifact_id=first,
                             detections_id=output("locate", "detections_data")))
    if identity == "video-frame-detect":
        return workflow(node("frame", "extract_frame", artifact_id=first, seconds=1),
                        node("detect", "detect_objects", artifact_id=output("frame", "image"), labels=["person", "cat"]))
    if identity == "video-repair":
        return workflow(node("frame", "extract_frame", artifact_id=first, frame=9000))
    if identity == "video-semantics":
        # This configured semantic operation consumes a public video through the same VLM gate.
        return workflow(node("frame", "extract_frame", artifact_id=first, seconds=1),
                        node("detect", "detect_objects", artifact_id=output("frame", "image"), labels=["cat"]),
                        node("semantic", "summarize_video", artifact_id=first, samples=3))
    if identity in {"geo-scene", "geo-units"}:
        return workflow(node("depth", "estimate_depth", artifact_id=first),
                        node("cloud", "make_point_cloud", artifact_id=first, depth_id=output("depth", "depth_data")))
    parameters = {"artifact_id": first}
    options = {
        "image-count": {"labels": ["person", "cat"]}, "image-person": {"labels": ["person"]},
        "image-cat": {"labels": ["cat"]}, "image-empty": {"queries": ["rhinoceros"]},
        "image-compare": {"reference_id": rest[0]} if rest else {},
        "seg-click": {"points": [[650, 510]], "labels": [1]},
        "seg-box": {"boxes": [[20, 60, 450, 490]]},
        "geo-depth-viz": {"color": "viridis"}, "video-sample": {"samples": 3},
        "video-clip": {"start": .5, "end": 1.5},
        "geo-sfm-small": {"image_ids": rest}, "data-create": {"image_ids": rest, "classes": ["person", "cat"]},
        "data-normal": {"reference_ids": rest},
    }
    if case["expected"]["min_steps"] > 1:
        raise ValueError("No fixed baseline was defined for this combination.")
    parameters.update(options.get(identity, {}))
    return {"tool": case["expected"]["tool"], "parameters": parameters}


def facts_match(data, expected):
    for key, value in expected.items():
        if key.endswith("_length"):
            if len(data.get(key.removesuffix("_length"), [])) != value:
                return False
        elif isinstance(value, dict):
            if not all(data.get(key, {}).get(label) == count for label, count in value.items()):
                return False
        elif data.get(key) != value:
            return False
    return True


def score(client, task, trace, graph, expected):
    steps = [(event["payload"]["name"], event["payload"]["result"]) for event in trace if event["type"] == "tool_result"]
    accepted_tools = DETECT if expected["tool"] in DETECT else {expected["tool"]}
    candidates = [record for tool, record in steps if tool in accepted_tools]
    grounded = any(facts_match(record["data"], expected["facts"]) for record in candidates)
    kind = expected["artifact"]
    media = [item for record in candidates for item in record["artifacts"] if item["kind"] == kind]
    intact = not kind
    if media:
        response = client.get(media[0]["url"], headers={"Range": "bytes=0-63"})
        intact = response.status_code in {200, 206} and len(response.content) > 0
    if expected["facts"].get("objects_length") == 3:
        intact = intact and len(media) >= 4
    versions = graph.get("versions", [])
    valid_plan = len(versions) > 0
    enough_steps = len(steps) >= expected["min_steps"]
    success = task["status"] == "completed" and valid_plan and grounded and intact and enough_steps
    return {"success": success, "task_state": task["status"], "error": task["error"],
            "valid_plan": valid_plan, "tool_selection": bool(candidates), "grounded": grounded,
            "artifact_complete": intact if kind else None, "multi_step_complete": enough_steps,
            "tool_calls": len([e for e in trace if e["type"]=="tool_started"]),
            "replans": max(0, len(versions)-1), "node_tools": [name for name, _ in steps],
            "semantic_checked": any(e["type"]=="verification" and e["payload"].get("state")=="checked" for e in trace),
            "node_timings": {ident: row.get("payload", {}).get("timings", {}) for ident, row in graph.get("nodes", {}).items()},
            "usage": [e["payload"] for e in trace if e["type"]=="usage"]}


def run_case(client, case, mode):
    outcome = {"id": case["id"], "mode": mode, "category": case["category"], "split": case["split"]}
    fixture_paths = [demo_asset(name) or (Path("examples")/name if (Path("examples")/name).is_file() else None)
                     for name in case["media"]]
    if not all(fixture_paths):
        return {**outcome, "applicability": "missing public fixture"}
    if mode == "vlm-only":
        if len(case["media"]) != 1 or case["media"][0] not in {"sample.jpg", "room.jpg"} or "counts" not in case["expected"]["facts"]:
            return {**outcome, "applicability": "structured artifacts or scoring contract unavailable"}
        start = perf_counter()
        response = client.post("/api/settings/benchmark-vlm", json={
            "id": case["id"], "fixture": case["media"][0], "instruction": case["instruction"],
            "fields": list(case["expected"]["facts"]),
        })
        response.raise_for_status()
        body = response.json()
        return {**outcome, "comparison": "shared_facts_only", "success": facts_match(body["facts"], case["expected"]["facts"]),
                "latency_ms": round(1000*(perf_counter()-start), 2), "usage": [body["usage"]]}
    created = client.post("/api/sessions", json={"title": case["id"]})
    created.raise_for_status()
    base = "/api/sessions/"+created.json()["id"]
    inputs = []
    for name, path in zip(case["media"], fixture_paths):
        response = client.post(base+"/media", params={"filename": name}, content=path.read_bytes())
        response.raise_for_status()
        inputs.append(response.json()["id"])
    body = {"prompt": case["instruction"], "input_ids": inputs, "benchmark_case": case["id"]}
    if mode.startswith("fixed"):
        try:
            body.update(fixed(case, inputs))
        except ValueError as error:
            return {**outcome, "applicability": str(error)}
        body["verify_policy"] = mode.removeprefix("fixed-") if mode != "fixed" else "full"
    else:
        body.update(agent=True, verify_policy=mode)
    start = perf_counter()
    response = client.post(base+"/tasks", json=body)
    if not response.is_success:
        return {**outcome, "success": False, "task_state": f"http_{response.status_code}",
                "error": str(response.json().get("detail"))[:400]}
    route = base+"/tasks/"+response.json()["id"]
    trace = client.get(route+"/events")
    trace.raise_for_status()
    latency = round(1000*(perf_counter()-start), 2)
    graph = client.get(route+"/graph").json()
    return {**outcome, "latency_ms": latency, **score(client, client.get(route).json(), results(trace.text),
                                                      graph, case["expected"])}


def summarize(rows):
    aggregate = {}
    for mode in dict.fromkeys(row["mode"] for row in rows):
        selected = [row for row in rows if row["mode"]==mode]
        applicable = [row for row in selected if row.get("applicability") is None]
        times = [row["latency_ms"] for row in applicable if "latency_ms" in row]
        metrics = {}
        for key in ("success", "valid_plan", "tool_selection", "grounded", "artifact_complete",
                    "multi_step_complete", "semantic_checked"):
            marked = [row[key] for row in applicable if row.get(key) is not None]
            metrics[key] = {"passed": sum(marked), "n": len(marked)}
        aggregate[mode] = {"selected": len(selected), "evaluated": len(applicable), "metrics": metrics,
                           "p50_ms": float(np.median(times)) if times else None,
                           "p95_ms": float(np.percentile(times, 95)) if times else None,
                           "tokens": sum(usage.get("total_tokens") or 0 for row in applicable for usage in row.get("usage", []))}
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8770")
    parser.add_argument("--mode", nargs="+", default=["full"], choices=[
        "full", "schema", "vision-only", "fixed", "fixed-schema", "fixed-vision-only", "vlm-only"])
    parser.add_argument("--split", default="pilot", choices=["pilot", "holdout", "fault", "followup", "all"])
    parser.add_argument("--case", nargs="+")
    parser.add_argument("--output", type=Path, default=Path("var/step4/agent.json"))
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_bytes())
    selected = [row for row in manifest["cases"] if row["id"] in args.case] if args.case else [
        row for row in manifest["cases"] if args.split == "all" or row["split"] == args.split]
    if not selected or (args.case and len(selected)!=len(set(args.case))):
        parser.error("At least one valid benchmark case is required.")
    evidence = {"schema": 1, "name": "VisionAgent-Bench", "case_count": len(manifest["cases"]),
                "seed": manifest["seed"], "rows": [], "groups": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=args.url, timeout=250, trust_env=False) as client:
        system = client.get("/api/system")
        system.raise_for_status()
        evidence["hardware"] = system.json()["hardware"]
        if any(not mode.startswith("fixed") for mode in args.mode):
            budget = client.get("/api/settings/experiment-budget")
            budget.raise_for_status()
        for case in selected:
            for mode in args.mode:
                try:
                    row = run_case(client, case, mode)
                except (httpx.HTTPError, ValueError) as error:
                    row = {"id": case["id"], "mode": mode, "success": False, "error": str(error)[:300]}
                evidence["rows"].append(row)
                evidence["groups"] = summarize(evidence["rows"])
                print(row["id"], mode, row.get("success", row.get("applicability")), flush=True)
                args.output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["id", "mode", "category", "split", "success", "latency_ms", "task_state", "applicability", "error"]
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(evidence["rows"])


if __name__ == "__main__":
    main()
