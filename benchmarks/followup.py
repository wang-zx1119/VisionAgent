"""Verify an actual online follow-up reuses a depth artifact and run a controlled repair."""
import argparse
import json
from pathlib import Path

import httpx

from scripts.verify_workflows import results
from visionagent.demo_media import demo_asset


def execute(client, route, title, ids, case):
    response = client.post(route+"/tasks", json={"prompt": title, "input_ids": ids, "agent": True, "benchmark_case": case})
    response.raise_for_status()
    task = route+"/tasks/"+response.json()["id"]
    response = client.get(task+"/events")
    response.raise_for_status()
    events = results(response.text)
    snapshot = client.get(task+"/graph").json()
    state = client.get(task).json()
    return state, events, snapshot


def signal(events, name):
    return [row["payload"]["result"] for row in events if row["type"]=="tool_result" and row["payload"]["name"]==name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8772")
    parser.add_argument("--output", type=Path, default=Path("var/step4/followup.json"))
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=240, trust_env=False) as client:
        client.get("/api/settings/experiment-budget").raise_for_status()
        response = client.post("/api/sessions", json={"title": "Online artifact handoff"})
        response.raise_for_status()
        route = "/api/sessions/"+response.json()["id"]
        uploaded = client.post(route+"/media", params={"filename": "room.jpg"}, content=demo_asset("room.jpg").read_bytes())
        uploaded.raise_for_status()
        source = uploaded.json()["id"]
        first, events, before = execute(client, route, "只计算这张房间照片的相对逆深度，并保存数值深度 Artifact。",
                                        [source], "followup-depth-first")
        outputs = signal(events, "estimate_depth")
        depth = next((row["id"] for item in outputs for row in item["artifacts"] if row["kind"]=="depth_data"), None)
        evidence = {"schema": 1, "first_status": first["status"], "first_depth_nodes": len(outputs)}
        if depth:
            second, reply, snapshot = execute(client, route,
                "使用本会话中我现在随任务提供的数值深度附件和原图反投影彩色点云。直接引用 depth_data，禁止重新估计深度。",
                [source, depth], "followup-depth-cloud")
            cloud = signal(reply, "make_point_cloud")
            reused = any(depth in row["payload"].get("input_checksums", {}) for row in snapshot["nodes"].values()
                         if row["payload"].get("tool")=="make_point_cloud")
            evidence.update(second_status=second["status"], repeated_depth_nodes=len(signal(reply, "estimate_depth")),
                            cloud_nodes=len(cloud), used_prior_depth=reused, point_count=cloud[-1]["data"]["point_count"] if cloud else None)
        repaired, history, after = execute(client, route,
            "进行一次边界恢复测试。初版按要求尝试裁剪精确坐标 [1000,650,1500,1000]，直接使用 transform_image；"
            "如果它在实际执行中失败，再根据图像尺寸重规划保留有效的交集。请不要在首版预先缩小这个测试坐标。",
            [source], "fault-crop-replan")
        evidence.update(repair_status=repaired["status"], repair_versions=len(after["versions"]),
                        repair_error=repaired["error"], injected_invalid_crop=True,
                        tool_errors=[row["payload"].get("error") for row in history if row["type"]=="tool_error"])
    print(json.dumps(evidence, ensure_ascii=False))
    args.output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
