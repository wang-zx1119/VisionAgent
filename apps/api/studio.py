import base64
import json
from io import BytesIO
from pathlib import Path
import re
from threading import Thread
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

from visionagent.api_ledger import usage_scope
from visionagent.catalog import MODELS, download
from visionagent.datasets import Annotation, Dataset, Sample
from visionagent.demo_media import demo_asset, manifest
from visionagent.media import open_image
from visionagent.preferences import Preferences, persist, public
from visionagent.providers import ProviderError
from visionagent.spatial import depth_stats, load_depth


class Device(BaseModel):
    device: Literal["auto","cpu","cuda","cuda-low"] = "auto"


class VisionBaseline(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    fixture: Literal["sample.jpg", "room.jpg"]
    instruction: str = Field(min_length=1, max_length=1000)
    fields: list[str] = Field(min_length=1, max_length=8)


class Review(BaseModel):
    annotations: list[Annotation] = Field(max_length=100)
    status: Literal["pending","auto","reviewed"]


def register_studio(app: FastAPI, cfg, require_session):
    reports = Path(__file__).resolve().parents[2] / "benchmarks" / "results"

    def public_report(name):
        if not re.fullmatch(r"[a-z0-9-]{1,64}\.json", name):
            raise HTTPException(404, "Benchmark report unavailable.")
        path = reports / name
        if path.is_symlink() or not path.is_file():
            raise HTTPException(404, "Benchmark report unavailable.")
        return path

    @app.get("/api/benchmarks")
    def benchmarks():
        return FileResponse(public_report("index.json"), media_type="application/json")

    @app.get("/api/benchmarks/{name}")
    def benchmark_file(name: str):
        return FileResponse(public_report(name), media_type="application/json", filename=name)

    def asset(session_id, ident, kind):
        require_session(session_id)
        store = app.state.store
        artifact = store.artifact(session_id,ident)
        if artifact is None or artifact["kind"]!=kind:
            raise HTTPException(404,"Artifact kind or location does not match.")
        return store.blobs / artifact["id"]

    @app.get("/api/sessions/{session_id}/artifacts")
    def inventory(session_id: str):
        require_session(session_id)
        return app.state.store.artifacts(session_id)

    @app.get("/api/demos")
    def examples():
        return manifest()

    @app.get("/api/search")
    def search(q: str = Query(min_length=1,max_length=120)):
        store = app.state.store
        query = q.strip().lower()
        if not query:
            return {"tasks":[],"artifacts":[]}
        tasks = store.query("SELECT id,session_id,prompt FROM tasks WHERE instr(lower(prompt),?)>0 "
                            "ORDER BY created_at DESC LIMIT 25",query)
        artifacts = store.query("SELECT * FROM artifacts WHERE instr(lower(name),?)>0 "
                                "ORDER BY created_at DESC LIMIT 40",query)
        for item in artifacts:
            item["url"] = f"/api/sessions/{item['session_id']}/artifacts/{item['id']}"
        return {"tasks":tasks,"artifacts":artifacts}

    @app.get("/api/demo-media/{name}")
    def sample(name: str):
        path = demo_asset(name)
        if path is None:
            raise HTTPException(404,"Demo media is unavailable. See the demo guide.")
        return FileResponse(path,media_type="video/mp4" if name.endswith(".mp4") else "image/jpeg")

    @app.get("/api/sessions/{session_id}/artifacts/{ident}/depth")
    def pixel(session_id: str, ident: str, x: int | None = None, y: int | None = None,
              x2: int | None = None, y2: int | None = None):
        path = asset(session_id,ident,"depth_data")
        try:
            values,_ = load_depth(path)
            point = (x,y) if x is not None and y is not None else None
            box = (x,y,x2,y2) if point and x2 is not None and y2 is not None else None
            return depth_stats(values,None if box else point,box)
        except ValueError as error:
            raise HTTPException(422,str(error)) from error

    @app.patch("/api/sessions/{session_id}/datasets/{ident}/samples/{sample_id}")
    def review(session_id: str, ident: str, sample_id: str, body: Review):
        path = asset(session_id,ident,"dataset_data")
        dataset = Dataset.model_validate_json(path.read_bytes())
        sample = next((row for row in dataset.samples if row.artifact_id==sample_id),None)
        if sample is None:
            raise HTTPException(404,"Sample is not in the dataset.")
        masks = {row.mask_artifact_id for row in sample.annotations if row.mask_artifact_id}
        if any(row.mask_artifact_id not in masks for row in body.annotations if row.mask_artifact_id):
            raise HTTPException(422,"A mask must originate from this image's annotations.")
        try:
            values = Sample.model_validate({**sample.model_dump(),**body.model_dump()})
            updated = Dataset.model_validate({**dataset.model_dump(),"parent_id":ident,"samples":[
                (values if row.artifact_id==sample_id else row).model_dump() for row in dataset.samples]})
        except ValidationError as error:
            raise HTTPException(422,"Review has an invalid class, bounding box or mask.") from error
        return app.state.store.put(session_id,None,"dataset-reviewed.json","application/json",
                                   "dataset_data",updated.model_dump_json().encode())

    @app.get("/api/model-manager")
    def manager():
        models = app.state.models
        return {"models":[models.info(),*models.extra.list()]}

    @app.post("/api/model-manager/{name}/download",status_code=202)
    def start_download(name: str):
        spec = MODELS.get(name)
        if spec is None:
            raise HTTPException(404,"Unknown optional model.")
        bank = app.state.models.extra
        with app.state.model_jobs_lock:
            if any(status.get("state")=="downloading" for status in bank.downloads.values()):
                raise HTTPException(409,"Another model download is in progress.")
            bank.downloads[name] = {"state":"downloading"}

            def work():
                def progress(data):
                    bank.downloads[name] = {"state":"downloading",**data}
                try:
                    download(bank.root,spec,progress)
                    bank.downloads[name] = {"state":"ready"}
                except Exception as error:
                    bank.downloads[name] = {"state":"error","error":type(error).__name__}
            Thread(target=work,daemon=True,name=f"download-{name}").start()
        return bank.downloads[name]

    @app.post("/api/model-manager/{name}/load")
    def load(name: str, body: Device):
        if name not in MODELS:
            raise HTTPException(404,"Unknown optional model.")
        bank = app.state.models.extra
        if not bank.lock.acquire(blocking=False):
            raise HTTPException(409,"Inference worker is busy.")
        try:
            _,metrics = bank.run(name,lambda *_:None,body.device)
            return metrics
        except (ImportError,RuntimeError) as error:
            raise HTTPException(422,str(error)) from error
        finally:
            bank.lock.release()

    @app.post("/api/model-manager/unload")
    def unload_all():
        models = app.state.models
        if not models.lock.acquire(blocking=False):
            raise HTTPException(409,"Inference worker is busy.")
        try:
            models.extra.unload()
            models.unload()
        finally:
            models.lock.release()
        return {"status":"unloaded"}

    @app.get("/api/settings")
    def settings():
        return public(cfg)

    @app.put("/api/settings")
    def update_settings(body: Preferences):
        models = app.state.models
        if not models.lock.acquire(blocking=False):
            raise HTTPException(409,"Wait for the current visual inference to finish.")
        try:
            old_device = cfg.device
            persist(cfg,body)
            if old_device != cfg.device:
                models.extra.unload()
                models.unload()
        except ImportError as error:
            raise HTTPException(503,"Windows settings require PyWin32 for DPAPI key storage.") from error
        except ValueError as error:
            raise HTTPException(422,str(error)) from error
        finally:
            models.lock.release()
        return public(cfg)

    @app.post("/api/settings/benchmark-vlm")
    def benchmark_vlm(body: VisionBaseline):
        runtime = app.state.runtime
        if runtime.ledger is None:
            raise HTTPException(404, "The benchmark endpoint is available in the isolated experiment app.")
        if not cfg.cloud_images or not cfg.vlm.configured:
            raise HTTPException(409, "A configured VLM and image permission are required.")
        path = demo_asset(body.fixture)
        if path is None:
            raise HTTPException(404, "Public fixture unavailable.")
        image = open_image(path)
        image.thumbnail((720, 720))
        stream = BytesIO()
        image.save(stream, format="JPEG", quality=82)
        encoded = base64.b64encode(stream.getvalue()).decode()
        messages = [{"role": "system", "content":
                     "Answer from the image alone. Return a plain JSON object with these keys: " + ", ".join(body.fields) +
                     ". For counts use a nested object keyed by category."},
                    {"role": "user", "content": [
                        {"type": "text", "text": body.instruction},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"+encoded}}]}]
        try:
            with usage_scope(case_id=body.id):
                turn = runtime.compatible(cfg.vlm).complete(messages, [], lambda _: None, lambda: None)
            raw = turn.text.strip().removeprefix("```json").removesuffix("```").strip()
            facts = json.loads(raw)
            if not isinstance(facts, dict):
                raise ValueError()
        except ProviderError as error:
            raise HTTPException(502, str(error)) from None
        except ValueError:
            raise HTTPException(502, "The baseline did not return the requested JSON object.") from None
        return {"facts": {key: facts.get(key) for key in body.fields}, "usage": turn.usage}

    @app.get("/api/settings/experiment-budget")
    def experiment_budget():
        ledger = app.state.runtime.ledger
        if ledger is None:
            raise HTTPException(404, "An isolated budget ledger is not enabled.")
        evidence = ledger.summary()
        evidence.pop("entries")
        return evidence

    @app.post("/api/settings/probe/{kind}")
    def probe(kind: Literal["llm", "vlm", "text", "thinking"]):
        endpoint = cfg.vlm if kind == "vlm" else cfg.llm
        if kind in {"text", "llm", "thinking"} and endpoint.deepseek:
            endpoint = endpoint.model_copy(update={"thinking": kind == "thinking"})
        if kind == "thinking" and not endpoint.deepseek:
            raise HTTPException(422, "This protocol probe requires official DeepSeek.")
        if not endpoint.configured:
            raise HTTPException(422,"Save a configured endpoint and model first.")
        if kind=="vlm" and not cfg.cloud_images:
            raise HTTPException(409,"Enable cloud image sharing to test the VLM.")
        session = app.state.runtime.compatible(endpoint)
        if kind in {"llm", "thinking"}:
            messages = [{"role":"user","content":"Call probe with value 'ready'. Do not reply in plain text."}]
            tools = [{"type":"function","function":{"name":"probe","description":"Return the probe value.",
                      "parameters":{"type":"object","properties":{"value":{"type":"string"}},"required":["value"]}}}]
        elif kind == "text":
            messages, tools = [{"role":"user", "content":"Reply with exactly this word: Porcelain"}], []
        else:
            from PIL import Image
            stream = BytesIO()
            Image.new("RGB",(32,32),"red").save(stream,format="PNG")
            encoded = base64.b64encode(stream.getvalue()).decode()
            messages = [{"role":"user","content":[{"type":"text","text":"Name the dominant color in one English word."},
                        {"type":"image_url","image_url":{"url":"data:image/png;base64,"+encoded}}]}]
            tools = []
        try:
            with usage_scope(case_id=f"probe-{kind}"):
                turn = session.complete(messages, tools, lambda _: None, lambda: None)
                first_usage = turn.usage
                if kind == "thinking":
                    if not turn.reasoning or not turn.calls or turn.calls[0].name != "probe" or json.loads(turn.calls[0].arguments).get("value") != "ready":
                        raise ProviderError("The thinking probe did not return a usable tool call.")
                    messages += [turn.assistant_message(), {"role": "tool", "tool_call_id": turn.calls[0].id,
                                 "content": "The probe returned ready. Answer with the word ready and finish."}]
                    turn = session.complete(messages, tools, lambda _: None, lambda: None)
        except (ProviderError, ValueError) as error:
            detail = str(error) if isinstance(error, ProviderError) else "Model returned invalid probe arguments."
            raise HTTPException(502, detail) from None
        try:
            if kind == "llm":
                supported = len(turn.calls) == 1 and turn.calls[0].name == "probe" and json.loads(turn.calls[0].arguments).get("value") == "ready"
            else:
                word = {"text": "porcelain", "thinking": "ready", "vlm": "red"}[kind]
                supported = word in turn.text.lower()
        except (AttributeError, ValueError):
            supported = False
        capability = {"llm": "streaming function calling", "text": "streaming text",
                      "thinking": "thinking tool round trip", "vlm": "image input"}[kind]
        return {"supported": supported, "capability": capability, "model": endpoint.model, "usage": turn.usage,
                **({"first_usage": first_usage} if kind == "thinking" else {})}
