"""Abruptly restart an isolated Windows Studio while a real workflow is running."""
import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep

import httpx

from scripts.verify_workflows import results
from visionagent.demo_media import demo_asset
from visionagent.plans import output


def service(script, port, data_dir):
    subprocess.run(
        ["pwsh", "-NoProfile", "-File", f"scripts/{script}.ps1", "-Port", str(port),
         *(["-TestMode"] if script == "start" else [])],
        env={**os.environ, "DATA_DIR": str(data_dir), "DEVICE": "cpu"},
        check=True, timeout=90,
    )


def submit(client):
    response = client.post("/api/sessions", json={"title": "Process recovery"})
    response.raise_for_status()
    base = f"/api/sessions/{response.json()['id']}"
    photo = client.post(base+"/media", params={"filename": "room.jpg"}, content=demo_asset("room.jpg").read_bytes())
    photo.raise_for_status()
    image = photo.json()["id"]
    task = client.post(base+"/tasks", json={"prompt": "Verify process recovery", "input_ids": [image], "plan": {
        "goal": "Verify process recovery", "nodes": [
            {"id": "resize", "tool": "transform_image", "parameters": {"artifact_id": image, "width": 640}},
            {"id": "depth", "tool": "estimate_depth", "parameters": {"artifact_id": image}, "depends_on": ["resize"]},
            {"id": "inspect", "tool": "media_metadata", "parameters": {"artifact_id": output("resize", "image")},
             "depends_on": ["depth"]},
        ]}})
    task.raise_for_status()
    return base+"/tasks/"+task.json()["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--output", type=Path, default=Path("var/step3-restart.json"))
    args = parser.parse_args()
    with TemporaryDirectory(prefix="va-step3-recovery-") as directory:
        path = Path(directory)
        running = False
        try:
            service("start", args.port, path)
            running = True
            with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=90, trust_env=False) as client:
                route = submit(client)
                pre = None
                deadline = monotonic()+45
                while monotonic() < deadline:
                    response = client.get(route+"/graph")
                    response.raise_for_status()
                    graph = response.json()
                    if graph["nodes"].get("depth", {}).get("state") == "running":
                        pre = graph["nodes"]["resize"]
                        break
                    sleep(0.05)
                if pre is None or pre["state"] != "completed":
                    raise ValueError("Could not isolate the in-progress node.")
                service("stop", args.port, path)
                running = False
                service("start", args.port, path)
                running = True
                paused = client.get(route).json()
                assert paused["status"] == "paused"
                resume_start = perf_counter()
                client.post(route+"/resume").raise_for_status()
                replay = client.get(route+"/events")
                replay.raise_for_status()
                resume_ms = (perf_counter()-resume_start)*1000
                trace = results(replay.text)
                stored = client.get(route+"/graph").json()
                resumed = client.get(route).json()
                assert resumed["status"] == "completed", resumed["error"]
                assert stored["nodes"]["resize"]["seq"] == pre["seq"]
                assert any(e["type"] == "checkpoint_reused" and e["payload"]["node_id"] == "resize" for e in trace)
                evidence = {"interrupted_node": "depth", "startup_state": paused["status"],
                            "final_state": resumed["status"], "reused_node": "resize",
                            "checkpoint_unchanged": True, "remaining_nodes": ["depth", "inspect"],
                            "versions": len(stored["versions"])}
                start = perf_counter()
                fresh = submit(client)
                client.get(fresh+"/events").raise_for_status()
                full_ms = (perf_counter()-start)*1000
                assert client.get(fresh).json()["status"] == "completed"
                fresh_nodes = client.get(fresh+"/graph").json()["nodes"]
                assert fresh_nodes["inspect"]["payload"]["result"]["data"]["width"] == stored["nodes"]["inspect"]["payload"]["result"]["data"]["width"]
                evidence.update(resume_ms=round(resume_ms,2), full_task_with_upload_ms=round(full_ms,2),
                                resume_recomputed_nodes=2, full_recomputed_nodes=3)
                args.output.write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
                print(json.dumps(evidence))
        finally:
            if running:
                service("stop", args.port, path)


if __name__ == "__main__":
    main()
