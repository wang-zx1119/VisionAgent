import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from threading import Lock
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from visionagent.config import Settings
from visionagent.graph_engine import LANE_CAPACITY
from visionagent.media import IMAGE_FORMATS, VIDEO_SUFFIXES, validate_upload
from visionagent.models import Models, hardware
from visionagent.preferences import apply_persisted
from visionagent.plans import ID as NODE_ID, PROFILE, Plan
from visionagent.runtime import QueueFull, Runtime
from visionagent.storage import Store, TERMINAL
from visionagent.demo_plans import DEMOS

from .studio import register_studio

ID = re.compile(r"^[0-9a-f]{32}$")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
DOWNLOAD_MIME = {"application/json", "text/csv"}
INLINE_MIME = set(IMAGE_FORMATS.values()) | set(VIDEO_SUFFIXES.values()) | {"text/plain"}


class Title(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(default="New session", min_length=1, max_length=100)


class TaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=8000)
    input_ids: list[str] = Field(default_factory=list, max_length=12)
    demo: str | None = None
    tool: str | None = None
    parameters: dict = Field(default_factory=dict)
    plan: Plan | None = None
    profile: PROFILE = "balanced"
    priority: int = Field(default=0, ge=-5, le=5)
    agent: bool = False
    locale: Literal["en", "zh"] | None = None
    benchmark_case: str | None = Field(default=None, pattern=r'^[a-z][a-z0-9_-]{0,47}$')
    verify_policy: Literal['full', 'vision-only', 'schema'] = 'full'

    @field_validator("input_ids")
    @classmethod
    def validate_ids(cls, ids: list[str]) -> list[str]:
        if len(ids) != len(set(ids)) or any(not ID.fullmatch(item) for item in ids):
            raise ValueError("Attachment IDs must be unique and valid.")
        return ids


def create_app(settings: Settings | None = None, *, serve_web: bool = True) -> FastAPI:
    cfg = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.getLogger("visionagent").setLevel(logging.INFO)
        store = Store(cfg.data_dir)
        store.recover()
        apply_persisted(cfg)
        models = Models(cfg)
        runtime = Runtime(store, cfg, models)
        app.state.store, app.state.models, app.state.runtime = store, models, runtime
        app.state.model_jobs_lock = Lock()
        try:
            yield
        finally:
            await run_in_threadpool(runtime.close)

    app = FastAPI(title="VisionAgent Studio", version="0.4.0", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, error):
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": list(row["loc"]), "msg":row["msg"], "type":row["type"]} for row in error.errors()
        ]})

    @app.middleware("http")
    async def origin_and_headers(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method in {"POST", "PATCH", "PUT", "DELETE"} and origin:
            if urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "Cross-origin mutations are disabled."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def require_session(session_id: str) -> dict:
        session = app.state.store.session(session_id) if ID.fullmatch(session_id) else None
        if session is None:
            raise HTTPException(404, "Session not found.")
        return session

    def require_task(session_id: str, task_id: str) -> dict:
        task = app.state.store.task(task_id) if ID.fullmatch(task_id) else None
        if task is None or task["session_id"] != session_id:
            raise HTTPException(404, "Task not found.")
        return task

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": app.version}

    @app.get("/api/system")
    def system():
        return {"hardware": hardware(), "detector": app.state.models.info(),
                "provider": {"mode": cfg.provider_mode, "llm_ready": cfg.llm.configured,
                             "llm_model": cfg.llm.model or None, "vlm_ready": cfg.vlm.configured,
                             "vlm_model": cfg.vlm.model or None},
                "upload_max_mb": cfg.upload_max_mb}

    @app.get("/api/resources")
    def resources():
        runtime = app.state.runtime
        rows = runtime.store.query("SELECT status,COUNT(*) AS count FROM tasks WHERE status IN ('pending','running') GROUP BY status")
        gpus = hardware()["gpus"]
        return {**runtime.models.extra.snapshot(), "detector": runtime.models.info(),
                "gpu_name": gpus[0]["name"] if gpus else None,
                "lane_capacity": LANE_CAPACITY, "queue": {row["status"]: row["count"] for row in rows}}

    @app.get("/api/tools")
    def tools():
        return [tool.describe() for tool in app.state.runtime.tools.values()]

    @app.get("/api/models")
    def models():
        return [app.state.models.info()]

    @app.post("/api/models/unload")
    def unload():
        if not app.state.models.unload():
            raise HTTPException(409, "Detector is in use.")
        return app.state.models.info()

    @app.get("/api/sessions")
    def sessions():
        return app.state.store.sessions()

    @app.post("/api/sessions", status_code=201)
    def create_session(body: Title):
        return app.state.store.create_session(body.title)

    @app.patch("/api/sessions/{session_id}")
    def rename_session(session_id: str, body: Title):
        require_session(session_id)
        return app.state.store.rename_session(session_id, body.title)

    @app.post("/api/sessions/{session_id}/media", status_code=201)
    async def upload(session_id: str, request: Request, filename: str):
        await run_in_threadpool(require_session, session_id)
        if not filename or len(filename) > 180 or any(
            char in filename for char in ("/", "\\", ":", "\x00", "\r", "\n")
        ) or filename in {".", ".."}:
            raise HTTPException(400, "Invalid upload filename.")
        suffix = Path(filename).suffix.lower()
        if suffix not in IMAGE_SUFFIXES and suffix not in VIDEO_SUFFIXES:
            raise HTTPException(415, "Choose JPEG, PNG, WebP, MP4, WebM, MOV or AVI.")
        limit = cfg.upload_max_mb * 1024**2
        length = request.headers.get("content-length")
        if length and int(length) > limit:
            raise HTTPException(413, "Upload exceeds the configured size limit.")
        storage = app.state.store
        with NamedTemporaryFile(dir=storage.root, delete=False) as output:
            temp = Path(output.name)
        try:
            from anyio import open_file

            async with await open_file(temp, "wb") as output:
                size = 0
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, "Upload exceeds the configured size limit.")
                    await output.write(chunk)
            try:
                mime, kind = await run_in_threadpool(validate_upload, temp, suffix)
            except ValueError as exc:
                raise HTTPException(415, str(exc)) from exc

            def persist():
                return storage.put(session_id, None, filename, mime, kind, temp.read_bytes())

            return await run_in_threadpool(persist)
        finally:
            temp.unlink(missing_ok=True)

    @app.get("/api/sessions/{session_id}/artifacts/{artifact_id}")
    def artifact(session_id: str, artifact_id: str, download: bool = False):
        store = app.state.store
        item = store.artifact(session_id, artifact_id) if ID.fullmatch(artifact_id) else None
        if item is None:
            raise HTTPException(404, "Artifact not found.")
        path = store.blobs / item["id"]
        if not path.is_file() or path.is_symlink():
            raise HTTPException(404, "Artifact file not found.")
        disposition = "attachment" if download or item["mime"] in DOWNLOAD_MIME or item["mime"] not in INLINE_MIME else "inline"
        return FileResponse(path, media_type=item["mime"], filename=item["name"], content_disposition_type=disposition)

    @app.get("/api/sessions/{session_id}/tasks")
    def history(session_id: str):
        require_session(session_id)
        return app.state.store.history(session_id)

    @app.post("/api/sessions/{session_id}/tasks", status_code=202)
    def submit(session_id: str, body: TaskInput):
        require_session(session_id)
        runtime = app.state.runtime
        store = app.state.store
        if sum(bool(value) for value in (body.demo, body.tool, body.plan, body.agent)) > 1:
            raise HTTPException(422, "Choose a demo, tool, structured plan or Agent mode.")
        if any(store.artifact(session_id, ident) is None for ident in body.input_ids):
            raise HTTPException(422, "Task references must belong to this session.")
        dispatch = {"profile": body.profile, "priority": body.priority}
        if body.locale:
            dispatch["locale"] = body.locale
        if body.benchmark_case:
            dispatch["benchmark_case"] = body.benchmark_case
        if body.verify_policy != "full":
            dispatch["verify_policy"] = body.verify_policy
        if body.demo:
            minimum = {"objects": 1, "traffic": 1, "room": 1, "sfm": 2, "inspection": 4, "dataset": 2, "nearest": 1}
            if body.demo not in DEMOS or len(body.input_ids) < minimum[body.demo]:
                raise HTTPException(422, "Choose a known workflow and provide its required input media.")
            dispatch["demo"] = body.demo
        elif body.tool:
            dispatch.update(tool=body.tool, parameters=body.parameters)
        elif body.plan:
            dispatch["plan"] = body.plan.model_dump(mode="json")
        workflow = bool(body.demo or body.tool or body.plan)
        provider = "workflow" if workflow else cfg.provider_mode
        if not workflow and (body.agent or provider == "live"):
            if not cfg.llm.configured or cfg.provider_mode != "live":
                raise HTTPException(503, "Configure a live language model before starting an Agent task.")
            dispatch["agent"] = True
        elif not workflow:
            dispatch = None
        if workflow:
            if body.plan and body.plan.semantic_verify:
                raise HTTPException(422, "Semantic review requires Agent mode.")
            try:
                runtime.graph.compile({"dispatch": dispatch, "session_id": session_id, "prompt": body.prompt,
                                       "input_ids": body.input_ids})
            except ValidationError as error:
                raise HTTPException(422, [{"loc": list(row["loc"]), "msg": row["msg"], "type": row["type"]}
                                          for row in error.errors()]) from error
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
        try:
            return runtime.schedule(lambda: store.create_task(session_id, body.prompt, body.input_ids, provider, dispatch),
                                    body.priority)
        except QueueFull as error:
            raise HTTPException(429, str(error)) from error

    @app.get("/api/sessions/{session_id}/tasks/{task_id}")
    def task(session_id: str, task_id: str):
        return require_task(session_id, task_id)

    @app.post("/api/sessions/{session_id}/tasks/{task_id}/cancel")
    def cancel(session_id: str, task_id: str):
        require_task(session_id, task_id)
        app.state.store.transition(task_id, "cancelled")
        return require_task(session_id, task_id)

    def require_graph(session_id, task_id):
        current = require_task(session_id, task_id)
        if not app.state.runtime.is_graph(current):
            raise HTTPException(409, "This task has no durable workflow.")
        return current

    @app.get("/api/sessions/{session_id}/tasks/{task_id}/graph")
    def graph_snapshot(session_id: str, task_id: str):
        require_task(session_id, task_id)
        return app.state.runtime.graph.snapshot(task_id)

    @app.post("/api/sessions/{session_id}/tasks/{task_id}/pause")
    def pause(session_id: str, task_id: str):
        require_graph(session_id, task_id)
        if not app.state.runtime.graph.checkpoints.command(task_id, pause=True):
            raise HTTPException(409, "Only a queued or running workflow can pause.")
        return require_task(session_id, task_id)

    def requeue(current, node=None):
        runtime = app.state.runtime
        checkpoint = runtime.graph.checkpoints
        task_id = current["id"]

        def prepare():
            live = app.state.store.task(task_id)
            allowed = {"paused", "failed", "cancelled", "completed"} if node else {"paused"}
            if live["status"] not in allowed:
                raise HTTPException(409, "Pause the workflow or wait for it to finish before replaying a node.")
            changed, version = set(), 0
            if node:
                versions = checkpoint.versions(task_id)
                if not versions:
                    raise HTTPException(404, "This task has no saved plan.")
                latest = versions[-1]
                graph = runtime.graph.build(live, Plan.model_validate(latest["raw"]), ready_only=False)
                if node not in graph.nodes:
                    raise HTTPException(404, "Node not found.")
                changed, version = graph.downstream({node}), latest["version"]
            if not checkpoint.resume(task_id, allowed, changed, version):
                raise HTTPException(409, "The workflow state changed. Refresh and retry.")
            return app.state.store.task(task_id)

        try:
            return runtime.schedule(prepare, (current["dispatch"] or {}).get("priority", 0))
        except QueueFull as error:
            raise HTTPException(429, str(error)) from error

    @app.post("/api/sessions/{session_id}/tasks/{task_id}/resume")
    def resume(session_id: str, task_id: str):
        return requeue(require_graph(session_id, task_id))

    @app.post("/api/sessions/{session_id}/tasks/{task_id}/nodes/{node_id}/retry")
    def retry_node(session_id: str, task_id: str, node_id: str):
        return requeue(require_graph(session_id, task_id), node_id)

    @app.post("/api/sessions/{session_id}/tasks/{task_id}/nodes/{node_id}/cancel")
    def cancel_node(session_id: str, task_id: str, node_id: str):
        require_graph(session_id, task_id)
        checkpoint = app.state.runtime.graph.checkpoints
        versions = checkpoint.versions(task_id)
        if not re.fullmatch(NODE_ID, node_id) or not versions or node_id not in {
            node["id"] for node in versions[-1]["plan"]["nodes"]
        }:
            raise HTTPException(404, "Node not found.")
        state = checkpoint.latest(task_id).get(node_id, {}).get("state")
        if state in {"completed", "failed", "skipped", "cancelled"} or not checkpoint.command(task_id, cancel=node_id):
            raise HTTPException(409, "This node already has a final outcome.")
        return require_task(session_id, task_id)

    @app.get("/api/sessions/{session_id}/tasks/{task_id}/events")
    async def events(session_id: str, task_id: str, request: Request, after: int = 0):
        await run_in_threadpool(require_task, session_id, task_id)
        last = request.headers.get("last-event-id")
        if last and (not last.isascii() or not last.isdecimal() or len(last) > 18):
            raise HTTPException(400, "Invalid Last-Event-ID.")
        cursor = max(after, int(last or 0), 0)

        def get_events(position):
            store = app.state.store
            current = store.task(task_id)
            return store.events(task_id, position), current["status"] in TERMINAL or current["status"] == "paused"

        async def stream():
            nonlocal cursor
            ticks = 0
            while not await request.is_disconnected():
                batch, terminal = await run_in_threadpool(get_events, cursor)
                for event in batch:
                    cursor = event["id"]
                    yield f"id: {cursor}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                if terminal and len(batch) < 250:
                    yield "event: done\ndata: {}\n\n"
                    return
                if len(batch) == 250:
                    continue
                if ticks % 50 == 0:
                    yield ": heartbeat\n\n"
                ticks += 1
                await asyncio.sleep(0.2)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    register_studio(app,cfg,require_session)
    web = Path(__file__).resolve().parents[1] / "web/dist"
    examples = Path(__file__).resolve().parents[2] / "examples"
    if examples.is_dir():
        @app.get("/examples/{name}")
        def sample(name: str):
            mime = {"sample.jpg": "image/jpeg", "sample.mp4": "video/mp4"}.get(name)
            path = examples / name
            if not mime or not path.is_file():
                raise HTTPException(404, "Example not found.")
            return FileResponse(path, media_type=mime)

    if serve_web and (web / "index.html").is_file():
        app.mount("/", StaticFiles(directory=web, html=True), name="studio")
    return app


app = create_app()
