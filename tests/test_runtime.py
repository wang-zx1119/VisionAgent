from threading import Event

import httpx
import pytest
from PIL import Image

from visionagent.config import Settings
from visionagent.contracts import DetectArgs
from visionagent.models import Models, TorchDetector
from visionagent.providers import Turn
from visionagent.runtime import Runtime
from visionagent.storage import Store


def test_cancellation_rejects_late_results(tmp_path):
    called, released = Event(), Event()

    class SlowProvider:
        def complete(self, messages, tools, emit, check):
            called.set()
            assert released.wait(5)
            emit("Late text")
            return Turn("Late answer")

    cfg = Settings(data_dir=tmp_path, provider_mode="test", device="cpu")
    store = Store(tmp_path)
    session = store.create_session("Test")
    running = store.create_task(session["id"], "running", [], "test")
    pending = store.create_task(session["id"], "pending", [], "test")
    runtime = Runtime(store, cfg, Models(cfg), SlowProvider())
    runtime.enqueue(running)
    runtime.enqueue(pending)
    try:
        assert called.wait(5)
        assert store.transition(pending["id"], "cancelled")
        assert store.transition(running["id"], "cancelled")
    finally:
        released.set()
        runtime.pool.shutdown(wait=True)
    for task in (running, pending):
        saved = store.task(task["id"])
        assert saved["status"] == "cancelled" and saved["answer"] is None
        assert not any(event["type"] in {"text", "report"} for event in store.events(task["id"]))


def test_restart_recovers_unfinished_tasks(tmp_path):
    store = Store(tmp_path)
    sess = store.create_session("Interrupted")
    task = store.create_task(sess["id"], "pending", [], "test")
    Store(tmp_path).recover()
    assert store.task(task["id"])["status"] == "failed"


def test_real_cpu_fallback_when_cuda_unavailable(monkeypatch):
    cfg = Settings(device="cuda-low")
    if not cfg.weights.is_file():
        pytest.skip("Local weights required.")
    monkeypatch.setattr("visionagent.models.hardware", lambda: {"cuda": False})
    detector = TorchDetector(cfg)
    assert detector.preferred_device == "cpu"
    detector.predict(Image.new("RGB", (320, 320)), DetectArgs(artifact_id="0" * 32))
    assert detector.actual_device == "cpu"
    detector.unload()
    assert detector.actual_device is None


def test_remote_detector_contract(monkeypatch):
    def handler(request):
        assert request.url == httpx.URL("https://detector.invalid/detect")
        assert "multipart/form-data" in request.headers["content-type"]
        assert b"image/jpeg" in request.read()
        return httpx.Response(200, json={
            "width": 16, "height": 16, "model": "protocol-fixture", "version": "1",
            "device": "test-service", "inference_ms": 0, "detections": [],
        })

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(httpx, "post", client.post)
        settings = Settings(device="remote", remote_model_url="https://detector.invalid/detect")
        result = Models(settings).predict(Image.new("RGB", (16, 16)), DetectArgs(artifact_id="0" * 32))
        assert result.model == "protocol-fixture"
