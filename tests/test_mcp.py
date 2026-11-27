from pathlib import Path
import asyncio
import os
import sys

import pytest

from visionagent.storage import Store


def test_mcp_tool_discovery_and_real_visual_call(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    store=Store(tmp_path)
    session=store.create_session("MCP verification")["id"]
    media=store.put(session,None,"sample.jpg","image/jpeg","image",Path("examples/sample.jpg").read_bytes())
    env={**os.environ,"MCP_DATA_DIR":str(tmp_path)}
    parameters=StdioServerParameters(command=sys.executable,args=["-m","visionagent.mcp_server"],env=env)

    async def exercise():
        async with stdio_client(parameters) as streams:
            async with ClientSession(*streams) as client:
                await client.initialize()
                tools=await client.list_tools()
                assert {item.name for item in tools.tools}=={"list_visual_tools","run_visual_tool"}
                catalog=await client.call_tool("list_visual_tools",{})
                assert not catalog.isError and "detect_open_vocab" in str(catalog.content)
                output=await client.call_tool("run_visual_tool",{
                    "session_id":session,"tool":"media_metadata","arguments":{"artifact_id":media["id"]},
                    "attachments":[media["id"]],
                })
                assert not output.isError
                data=output.structuredContent
                assert data["task"]["status"]=="completed"
                assert data["results"][0]["result"]["data"]["width"]==960

    asyncio.run(asyncio.wait_for(exercise(),timeout=30))
