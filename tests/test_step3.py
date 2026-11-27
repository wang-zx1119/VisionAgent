from io import BytesIO
from time import monotonic, sleep
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from apps.api.main import create_app
from visionagent.config import Settings
from visionagent.plans import Graph, GraphError, Node, Plan, output
from visionagent.storage import Store
from visionagent.tools import registry
from visionagent.models import Models
from visionagent.verification import VerificationError, verify


@pytest.fixture
def app_client(tmp_path):
    cfg = Settings(data_dir=tmp_path, provider_mode="test", device="cpu")
    with TestClient(create_app(cfg, serve_web=False)) as client:
        yield client


def session(client):
    ident = client.post("/api/sessions", json={"title": "Step 3"}).json()["id"]
    return "/api/sessions/" + ident


def upload(client, base, name, content):
    response = client.post(base+"/media", params={"filename": name}, content=content)
    response.raise_for_status()
    return response.json()


def demo_image(client, base):
    buffer = BytesIO()
    Image.new("RGB", (50, 32), "#ad9c7f").save(buffer, format="PNG")
    return upload(client, base, "input.png", buffer.getvalue())


def queued(client, base, asset, nodes):
    response = client.post(base+"/tasks", json={
        "prompt": "Run checked local workflow", "input_ids": [asset["id"]],
        "plan": {"goal": "Run checked local workflow", "nodes": nodes},
    })
    response.raise_for_status()
    return base+"/tasks/"+response.json()["id"]


def settled(client, route):
    deadline = monotonic()+24
    while monotonic() < deadline:
        task = client.get(route).json()
        if task["status"] not in {"pending", "running"}:
            return task
        sleep(0.03)
    raise AssertionError("Task did not reach a checkpoint")


def test_graph_topology_cycles_and_types(tmp_path):
    tools = registry(Models(Settings(data_dir=tmp_path)), None)
    ident = "a"*32
    attachments = {ident: {"kind": "image"}}
    source = Node(id="resize", tool="transform_image", parameters={"artifact_id": ident})
    sink = Node(id="inspect", tool="media_metadata", parameters={"artifact_id": output("resize", "image")})
    plan = Plan(goal="inspect resized image", nodes=[sink, source])
    graph = Graph(plan, tools, attachments)
    assert graph.order == ("resize", "inspect")
    assert graph.downstream({"resize"}) == {"resize", "inspect"}
    with pytest.raises(GraphError, match="cycle"):
        Graph(plan.model_copy(update={"nodes": [sink, source.model_copy(update={"depends_on": ["inspect"]})]}),
              tools, attachments)
    for parameters in [{"artifact_id": "b"*32}, {"artifact_id": output("resize", "depth_data")}]:
        with pytest.raises(GraphError):
            Graph(plan.model_copy(update={"nodes": [sink.model_copy(update={"parameters": parameters}), source]}),
                  tools, attachments)


def test_conditional_skip_artifact_cache_and_scope(app_client):
    client = app_client
    base = session(client)
    artifact = demo_image(client, base)
    params = {"artifact_id": artifact["id"]}
    nodes = [
        {"id": "inspect", "tool": "media_metadata", "parameters": params},
        {"id": "unused", "tool": "transform_image", "parameters": params,
         "condition": {"node": "inspect", "field": "width", "operator": "gt", "value": 80}},
        {"id": "resize", "tool": "transform_image", "parameters": {"artifact_id": artifact["id"], "width": 24}},
    ]
    route = queued(client, base, artifact, nodes)
    assert settled(client, route)["status"] == "completed"
    first = client.get(route+"/graph").json()
    assert first["nodes"]["unused"]["state"] == "skipped"
    result = first["nodes"]["resize"]["payload"]["result"]["artifacts"][0]
    duplicate = queued(client, base, artifact, nodes)
    assert settled(client, duplicate)["status"] == "completed"
    graph = client.get(duplicate+"/graph").json()
    payload = graph["nodes"]["resize"]["payload"]
    assert payload["reused"] == "session-cache"
    assert payload["result"]["artifacts"][0]["id"] == result["id"]
    assert client.get(route.replace(base, session(client))+"/graph").status_code == 404
    assert client.post(duplicate+"/nodes/resize/retry").status_code == 200
    assert settled(client, duplicate)["status"] == "completed"
    graph = client.get(duplicate+"/graph").json()
    assert graph["nodes"]["resize"]["payload"]["result"]["artifacts"][0]["id"] != result["id"]
    assert any(row["state"] == "invalidated" for row in graph["history"]["resize"])


def test_real_frame_replan_preserves_independent_checkpoint(app_client):
    from visionagent.demo_media import demo_asset

    path = demo_asset("traffic.mp4")
    if not path:
        pytest.skip("Install Step 2 traffic media.")
    client = app_client
    base = session(client)
    video = upload(client, base, "traffic.mp4", path.read_bytes())
    nodes = [
        {"id": "metadata", "tool": "media_metadata", "parameters": {"artifact_id": video["id"]}},
        {"id": "frame", "tool": "extract_frame", "parameters": {"artifact_id": video["id"], "frame": 100000}},
        {"id": "inspect", "tool": "media_metadata", "parameters": {"artifact_id": output("frame", "image")}},
    ]
    route = queued(client, base, video, nodes)
    assert settled(client, route)["status"] == "completed"
    snapshot = client.get(route+"/graph").json()
    assert len(snapshot["versions"]) == 2
    assert snapshot["nodes"]["metadata"]["version"] == 1
    assert snapshot["nodes"]["frame"]["version"] == 2
    assert snapshot["nodes"]["inspect"]["state"] == "completed"
    stream = client.get(route+"/events").text
    assert '"type": "checkpoint_reused"' in stream and '"type": "tool_error"' in stream


def test_restart_and_invalid_checkpoint_outputs(tmp_path, monkeypatch):
    from visionagent.runtime import Runtime
    from visionagent.checkpoints import artifact_checksum, fingerprints

    cfg = Settings(data_dir=tmp_path, device="cpu", provider_mode="test")
    store = Store(tmp_path)
    session_id = store.create_session("Restart")["id"]
    buffer = BytesIO()
    Image.new("RGB", (40, 32)).save(buffer, format="PNG")
    media = store.put(session_id, None, "source.png", "image/png", "image", buffer.getvalue())
    node = Node(id="resize", tool="transform_image", parameters={"artifact_id": media["id"], "width": 20})
    plan = Plan(goal="Resize", nodes=[node])
    task = store.create_task(session_id, "Resize", [media["id"]], "workflow", {"plan": plan.model_dump(mode="json")})
    first = Runtime(store, cfg, Models(cfg))
    assert store.transition(task["id"], "running")
    graph = first.graph.compile(task)
    version = first.graph.checkpoints.save_plan(task["id"], graph, "initial")
    tool = graph.tools[node.tool]
    args = graph.resolve(node, {})
    signature, _, _ = fingerprints(store, session_id, tool, args, "balanced", "cpu", False, "torch",
                                     first.graph.versions_for, "vision")
    old = store.put(session_id, task["id"], "old.png", "image/png", "image", buffer.getvalue())
    first.graph.checkpoints.update(task["id"], version, "resize", "completed", {
        "result": {"kind": "image", "data": {}, "artifacts": [old]}, "tool": tool.id, "elapsed_ms": 1,
        "output_checksums": {old["id"]: artifact_checksum(store, session_id, old["id"])},
    }, signature)
    (store.blobs/old["id"]).write_bytes(b"changed")
    first.pool.shutdown()
    first.graph.close()
    with TestClient(create_app(cfg, serve_web=False)) as client:
        route = f"/api/sessions/{session_id}/tasks/{task['id']}"
        assert client.get(route).json()["status"] == "paused"
        assert client.post(route+"/resume").status_code == 200
        assert settled(client, route)["status"] == "completed"
        graph = client.get(route+"/graph").json()
        assert graph["nodes"]["resize"]["payload"]["result"]["artifacts"][0]["id"] != old["id"]
        assert len(graph["versions"]) == 1


def test_parallel_cpu_nodes_pause_boundary_and_resume(tmp_path, monkeypatch):
    import visionagent.runtime as runner
    from dataclasses import replace
    from threading import Event

    cfg = Settings(data_dir=tmp_path, device="cpu", provider_mode="test")
    original = runner.registry
    overlap = Barrier(2)
    started, release = Event(), Event()

    def proxy(*args):
        tools = original(*args)
        metadata = tools["media_metadata"]

        def work(ctx, args):
            overlap.wait(timeout=10)
            started.set()
            assert release.wait(10)
            return metadata.run(ctx, args)

        tools[metadata.id] = replace(metadata, run=work)
        return tools

    monkeypatch.setattr(runner, "registry", proxy)
    with TestClient(create_app(cfg, serve_web=False)) as client:
        base = session(client)
        img = demo_image(client, base)
        parameters = {"artifact_id": img["id"]}
        nodes = [
            {"id": "one", "tool": "media_metadata", "parameters": parameters},
            {"id": "two", "tool": "media_metadata", "parameters": parameters},
            {"id": "final", "tool": "transform_image", "parameters": parameters, "depends_on": ["one", "two"]},
        ]
        route = queued(client, base, img, nodes)
        try:
            assert started.wait(10)
            assert client.post(route+"/pause").status_code == 200
        finally:
            release.set()
        assert settled(client, route)["status"] == "paused"
        initial = client.get(route+"/graph").json()["nodes"]
        assert initial["one"]["state"] == initial["two"]["state"] == "completed"
        assert "final" not in initial
        assert client.post(route+"/resume").status_code == 200
        assert settled(client, route)["status"] == "completed"
        after = client.get(route+"/graph").json()["nodes"]
        assert after["one"]["seq"] == initial["one"]["seq"] and after["two"]["seq"] == initial["two"]["seq"]
        assert after["final"]["state"] == "completed"


def test_oom_recovery_releases_attempts_and_preserves_progress(monkeypatch, tmp_path):
    import torch
    from visionagent.local_models import LocalModels
    from visionagent.scheduler import PROFILE

    monkeypatch.setattr("visionagent.local_models.installed", lambda *args: True)
    monkeypatch.setattr("visionagent.local_models.hardware", lambda: {"cuda": True})
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    bank = LocalModels(Settings(data_dir=tmp_path, scheduler_policy="lru"), lambda: True)
    attempts = []

    def controlled(name, operation, device, onnx_model):
        attempts.append((device, PROFILE.get()))
        if device != "cpu":
            raise torch.cuda.OutOfMemoryError("injected to test recovery")
        return "cpu evidence", {"device": device}

    monkeypatch.setattr(bank, "_run", controlled)
    result, metrics = bank.run("grounding-dino", None)
    assert result == "cpu evidence"
    assert attempts == [("cuda:0", "balanced"), ("cuda:0", "fast"), ("cpu", "balanced")]
    assert metrics["fallback"] == "CUDA out of memory"
    assert bank.counters["oom"] == 2 and bank.counters["cpu_fallbacks"] == 1


def test_lru_and_resource_headroom(monkeypatch, tmp_path):
    import torch
    from visionagent.local_models import LocalModels

    monkeypatch.setattr("visionagent.local_models.installed", lambda *args: True)
    monkeypatch.setattr("visionagent.local_models.build", lambda *args: (torch.nn.Identity(), None))
    settings = Settings(data_dir=tmp_path, scheduler_policy="lru", device="cpu")
    bank = LocalModels(settings, lambda: True)
    operation = lambda model, _, device: int(model(torch.tensor(1)).item())
    for name in ["mobilenet", "rt-detr", "sam2", "mobilenet", "depth-anything"]:
        assert bank.run(name, operation)[0] == 1
    assert bank.counters["hits"] == 1 and bank.counters["evictions"] == 1
    assert "rt-detr" not in {key[0] for key in bank.residents}
    settings.scheduler_policy = "resource-aware"
    monkeypatch.setattr(bank, "memory", lambda: {"free_mib": 250, "allocated_mib": 2800})
    assert bank.admit("moge2", "cuda:0") == "cpu"
    settings.scheduler_policy = "no-cache"
    bank.run("mobilenet", operation)
    assert not bank.residents


def test_verifier_rejects_bad_images_and_preserves_raw(tmp_path):
    store = Store(tmp_path)
    ident = store.create_session("Verifier")["id"]
    asset = store.put(ident, None, "invalid.png", "image/png", "image", b"not a PNG")
    result = {"kind": "image", "data": {}, "artifacts": [asset]}
    with pytest.raises(VerificationError) as caught:
        verify(store, ident, result)
    assert caught.value.output == result
    assert caught.value.findings[0]["code"] == "image_format"


def test_priority_and_queue_capacity(tmp_path, monkeypatch):
    from threading import Event
    from visionagent.runtime import QueueFull, Runtime

    cfg = Settings(data_dir=tmp_path)
    runtime = Runtime(Store(tmp_path), cfg, Models(cfg))
    entered, release = Event(), Event()
    order = []

    def execute(task):
        order.append(task["index"])
        if task["index"] == 0:
            entered.set()
            assert release.wait(5)

    monkeypatch.setattr(runtime, "execute", execute)
    runtime.schedule(lambda: {"index": 0}, 0)
    try:
        assert entered.wait(5)
        for index in range(1, 17):
            runtime.schedule(lambda: {"index": index}, index % 3)
        with pytest.raises(QueueFull):
            runtime.schedule(lambda: pytest.fail("A full queue must not persist a task"), 5)
    finally:
        release.set()
        runtime.close()
    assert order == [0, *sorted(range(1, 17), key=lambda item: (-(item % 3), item))]


def test_api_call_budget_is_durable(tmp_path):
    from visionagent.checkpoints import Checkpoints
    from visionagent.plans import Budget
    from visionagent.providers import ProviderError

    store = Store(tmp_path)
    session_id = store.create_session("Provider limits")["id"]
    task_id = store.create_task(session_id, "Inspect", [], "live")["id"]
    budget = Budget(max_api_calls=2, max_tokens=2000)
    Checkpoints(store).reserve_request(task_id, budget, 650, 0.001, 0.003)
    Checkpoints(Store(tmp_path)).reserve_request(task_id, budget, 650, 0.001, 0.003)
    with pytest.raises(ProviderError, match="budget"):
        Checkpoints(Store(tmp_path)).reserve_request(task_id, budget, 650, 0.001, 0.003)


def test_agent_mode_validates_a_structured_provider_response(tmp_path, monkeypatch):
    import json
    from visionagent.config import Endpoint
    from visionagent.providers import Call, Turn
    from visionagent.runtime import Runtime

    class LocalProtocolFixture:
        def complete(self, messages, schemas, emit, check):
            check()
            assert schemas[0]["function"]["name"] == "submit_plan"
            request = json.loads(messages[-1]["content"])
            source = request["attachments"][0]["id"]
            assert "transform_image" in {row["name"] for row in request["tools"]}
            plan = Plan(goal="Inspect a resized image", nodes=[
                Node(id="resize", tool="transform_image", parameters={"artifact_id": source, "width": 20}),
                Node(id="read", tool="media_metadata", parameters={"artifact_id": output("resize", "image")}),
            ])
            return Turn(calls=[Call("fixture", "submit_plan", plan.model_dump_json())])

    monkeypatch.setattr(Runtime, "compatible", lambda self, endpoint: LocalProtocolFixture())
    cfg = Settings(data_dir=tmp_path, provider_mode="live", device="cpu",
                   llm=Endpoint(base_url="https://protocol-fixture.invalid/v1", model="test-only"))
    with TestClient(create_app(cfg, serve_web=False)) as client:
        base = session(client)
        asset = demo_image(client, base)
        response = client.post(base+"/tasks", json={"prompt": "describe", "agent": True, "input_ids": [asset["id"]]})
        response.raise_for_status()
        route = base+"/tasks/"+response.json()["id"]
        assert settled(client, route)["status"] == "completed"
        nodes = client.get(route+"/graph").json()["nodes"]
        assert nodes["read"]["payload"]["result"]["data"]["width"] == 20
