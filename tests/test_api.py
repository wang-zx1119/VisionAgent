import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from visionagent.config import Settings

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture()
def client(tmp_path):
    cfg = Settings(data_dir=tmp_path, provider_mode="test", device="cpu", upload_max_mb=1)
    with TestClient(create_app(cfg, serve_web=False)) as browser:
        yield browser


def session(client) -> str:
    response = client.post("/api/sessions", json={"title": "Test workspace"})
    assert response.status_code == 201
    return f"/api/sessions/{response.json()['id']}"


def upload(client, url, name):
    content = (EXAMPLES / name).read_bytes()
    response = client.post(f"{url}/media", params={"filename": name}, content=content)
    assert response.status_code == 201, response.text
    return response.json()


def run(client, url, prompt, *artifacts):
    response = client.post(url + "/tasks", json={"prompt": prompt, "input_ids": [
        item["id"] for item in artifacts
    ]})
    assert response.status_code == 202, response.text
    route = url + "/tasks/" + response.json()["id"]
    stream = client.get(route + "/events")
    assert stream.headers["content-type"].startswith("text/event-stream")
    assert "event: done" in stream.text
    events = [json.loads(line[6:]) for line in stream.text.splitlines()
              if line.startswith("data: {") and line != "data: {}"]
    assert [event["payload"]["status"] for event in events if event["type"] == "status"][:2] == ["pending", "running"]
    task = client.get(route).json()
    assert task["status"] in {"completed", "failed"}
    return task, route, events


def results(events):
    return [event["payload"]["result"] for event in events if event["type"] == "tool_result"]


def test_health_registry_and_config(client):
    assert client.get("/api/health").json()["status"] == "ok"
    system = client.get("/api/system").json()
    assert system["provider"]["mode"] == "test"
    assert system["detector"]["selected_device"] == "cpu"
    assert {
        "media_metadata", "transform_image", "extract_frame", "detect_objects"
    }.issubset({item["id"] for item in client.get("/api/tools").json()})
    assert client.get("/api/models").json()[0]["id"].startswith("ssdlite")
    assert client.post("/api/models/unload").json()["loaded_device"] is None


def test_missing_live_provider(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path), serve_web=False)) as browser:
        url = session(browser)
        assert browser.post(url + "/tasks", json={"prompt": "Identify objects"}).status_code == 503


def test_upload_validation_and_access(client):
    first, second = session(client), session(client)
    for name, code in (("../bad.jpg", 400), ("bad.exe", 415), ("bad.jpg", 415)):
        assert client.post(first + "/media", params={"filename": name}, content=b"bogus").status_code == code
    assert client.post(first + "/media?filename=big.jpg", content=b"x" * (1024**2 + 1)).status_code == 413
    assert client.post(first + "/media?filename=big.jpg", content=iter([b"x" * 700_000] * 2)).status_code == 413
    valid = upload(client, first, "sample.jpg")
    assert client.get(valid["url"]).headers["content-type"] == "image/jpeg"
    assert client.get(second + "/artifacts/" + valid["id"]).status_code == 404
    assert client.get(first + "/artifacts/not-an-id").status_code == 404
    assert client.post(second + "/tasks", json={"prompt": "Anything", "input_ids": [valid["id"]]}).status_code == 422
    assert client.post("/api/sessions", headers={"Origin": "https://example.org"}, json={}).status_code == 403


def test_session_metadata_transform_history_and_replay(client):
    url = session(client)
    assert client.patch(url, json={"title": "Renamed session"}).json()["title"] == "Renamed session"
    img = upload(client, url, "sample.jpg")
    task, route, events = run(client, url, "读取媒体信息", img)
    assert task["status"] == "completed"
    assert results(events)[0]["data"]["width"] == 960
    assert client.get(url + "/tasks").json()[0]["id"] == task["id"]
    cursor = events[-2]["id"]
    replay = client.get(route + "/events", headers={"Last-Event-ID": str(cursor)}).text
    assert f"id: {events[-1]['id']}" in replay and f"id: {cursor}\n" not in replay
    _, _, events = run(client, url, "缩放至 320 像素宽", img)
    converted = results(events)[0]
    assert converted["data"] == {"width": 320, "height": 160}
    assert client.get(converted["artifacts"][0]["url"], params={"download": True}).content.startswith(b"\x89PNG")


def test_validation_and_failed_state(client):
    url = session(client)
    img = upload(client, url, "sample.jpg")
    task, route, events = run(client, url, "测试无效参数", img)
    assert task["status"] == "failed" and "failed" in task["error"]
    assert any("threshold" in trace["payload"]["error"] for trace in events if trace["type"] == "tool_error")
    assert client.post(route + "/cancel").json()["status"] == "failed"


def test_real_detection_and_video_tool_chain(client):
    cfg = Settings.from_env()
    if not cfg.weights.exists():
        pytest.skip("Run python -m scripts.download_model to test real inference.")
    url = session(client)
    photo = upload(client, url, "sample.jpg")
    for prompt, expected in (("识别并统计图片中的所有物体", {"person", "cat"}),
                             ("只检测图片中的人物", {"person"})):
        task, _, events = run(client, url, prompt, photo)
        assert task["status"] == "completed", task
        detection = results(events)[0]
        assert set(detection["data"]["counts"]) == expected
        assert detection["data"]["device"] == "cpu"
        assert detection["data"]["detections"]
        downloaded = client.get(detection["artifacts"][1]["url"])
        assert downloaded.json()["counts"] == detection["data"]["counts"]
        assert "attachment" in downloaded.headers["content-disposition"]
        assert any(event["type"] == "text" for event in events)
    clip = upload(client, url, "sample.mp4")
    assert client.get(clip["url"], headers={"Range": "bytes=0-99"}).status_code == 206
    _, _, meta_events = run(client, url, "读取媒体信息", clip)
    assert results(meta_events)[0]["data"]["duration_seconds"] == 3
    task, _, events = run(client, url, "提取视频第 1 秒的画面并检测物体", clip)
    assert task["status"] == "completed", task
    extracted, detected = results(events)
    assert extracted["data"]["frame"] == 20 and extracted["data"]["seconds"] == 1
    assert detected["data"]["source_artifact_id"] == extracted["artifacts"][0]["id"]
    assert detected["data"]["total"] >= 1
