"""Run the optional MCP adapter over stdio with the existing visual runtime."""
import json
import logging
import sys
from pathlib import Path
from threading import Lock
from typing import Any

from pydantic import BaseModel

from .config import Settings
from .models import Models
from .runtime import Runtime
from .storage import Store

logging.basicConfig(stream=sys.stderr, level=logging.WARNING)


class VisualInvocation(BaseModel):
    task: dict[str, Any]
    results: list[dict[str, Any]]


def create_server(settings):
    from mcp.server.fastmcp import FastMCP

    # The stdio process uses its own database and executor unless MCP_DATA_DIR is set.
    store = Store(settings.data_dir)
    runtime = Runtime(store,settings,Models(settings))
    execute_lock = Lock()
    server = FastMCP("VisionAgent visual tools")

    @server.tool()
    def list_visual_tools() -> list[dict]:
        """Discover available local visual tools and parameter schemas."""
        return [tool.describe() for tool in runtime.tools.values() if tool.resources!="remote"]

    @server.tool()
    def run_visual_tool(session_id: str, tool: str, arguments: dict, attachments: list[str]) -> VisualInvocation:
        """Run an allowlisted local visual tool against existing session artifact IDs."""
        target = runtime.tools.get(tool)
        if target is None or target.resources=="remote":
            raise ValueError("Unknown local visual tool.")
        if store.session(session_id) is None or not attachments or len(attachments)>12:
            raise ValueError("Provide a valid local session and 1–12 attachment IDs.")
        if any(store.artifact(session_id,item) is None for item in attachments):
            raise ValueError("All attachments must belong to the selected session.")
        parameters = target.args.model_validate(arguments).model_dump(mode="json")
        task = store.create_task(session_id,tool,attachments,"workflow",{"tool":tool,"parameters":parameters})
        with execute_lock:
            runtime.execute(task)
        return VisualInvocation(task=store.task(task["id"]),
                                results=[event["payload"] for event in store.events(task["id"])
                                         if event["type"] in {"tool_result","tool_error"}])

    return server


if __name__=="__main__":
    import os

    cfg=Settings.from_env()
    cfg.data_dir=Path(os.environ.get("MCP_DATA_DIR","var/mcp"))
    create_server(cfg).run()
