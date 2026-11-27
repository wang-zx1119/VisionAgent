"""Probe only authorized local Studio providers; optionally verify natural-language DAG execution."""
import argparse
import json
from pathlib import Path

import httpx

from scripts.verify_workflows import results


def probe(client, name):
    response = client.post(f"/api/settings/probe/{name}")
    if not response.is_success:
        raise SystemExit(f"{name}: {response.json()['detail']}")
    info = response.json()
    print(json.dumps(info, ensure_ascii=False))
    if not info["supported"]:
        raise SystemExit(f"{name}: required capability was not verified.")


def agent(client, image, semantic):
    session = client.post("/api/sessions", json={"title": "Online Agent acceptance"})
    session.raise_for_status()
    base = f"/api/sessions/{session.json()['id']}"
    media = client.post(base+"/media", params={"filename": image.name}, content=image.read_bytes())
    media.raise_for_status()
    instructions = (
        "读取附件尺寸，检测并统计人和猫，再按检测结果执行实例分割。使用至少两个相互依赖的节点。"
        "最后通过语义核验确认视觉证据和任务目标是否一致。" if semantic else
        "读取附件尺寸，检测并统计人和猫，再按检测结果执行实例分割。使用至少两个相互依赖的节点。"
    )
    response = client.post(base+"/tasks", json={"prompt": instructions, "input_ids": [media.json()["id"]], "agent": True})
    response.raise_for_status()
    route = base+"/tasks/"+response.json()["id"]
    response = client.get(route+"/events")
    response.raise_for_status()
    status = client.get(route).json()
    graph = client.get(route+"/graph").json()
    task_events = results(response.text)
    if status["status"] != "completed" or not graph["versions"]:
        raise SystemExit(f"Agent workflow {status['status']}: {status['error']}")
    plan = graph["versions"][-1]["plan"]
    if not any(node["dependencies"] for node in plan["nodes"]) or len([
        row for row in graph["nodes"].values() if row["state"] == "completed"
    ]) < 2:
        raise SystemExit("The live planner did not complete a multi-node dependency chain.")
    reviewed = any(row["type"] == "verification" and row["payload"].get("state") == "checked" for row in task_events)
    print(json.dumps({"status": status["status"], "nodes": len(plan["nodes"]), "plan_versions": len(graph["versions"]),
                      "semantic_review": reviewed, "usage": [row["payload"] for row in task_events if row["type"]=="usage"]},
                     ensure_ascii=False))
    if semantic and not reviewed:
        raise SystemExit("The live Agent did not complete the requested semantic review.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--llm-only", action="store_true")
    parser.add_argument("--run-agent", action="store_true")
    parser.add_argument("--probe-extras", action="store_true", help="Also test basic text and DeepSeek thinking tools.")
    parser.add_argument("--image", type=Path, default=Path("examples/sample.jpg"),
                        help="Use an authorized image. An Agent may send it to the configured VLM.")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=950 if args.run_agent else 100, trust_env=False) as client:
        response = client.get("/api/system")
        response.raise_for_status()
        provider = response.json()["provider"]
        if provider["mode"] != "live" or not provider["llm_ready"]:
            raise SystemExit("Online acceptance requires a live LLM endpoint saved in Studio settings.")
        if not args.llm_only and not provider["vlm_ready"]:
            raise SystemExit("Online acceptance requires the configured VLM. Use --llm-only for planner-only acceptance.")
        probes = ["llm"] if args.llm_only else ["llm", "vlm"]
        if args.probe_extras:
            probes = ["text", *probes, "thinking"]
        for kind in probes:
            probe(client, kind)
        if args.run_agent:
            agent(client, args.image, not args.llm_only)


if __name__ == "__main__":
    main()
