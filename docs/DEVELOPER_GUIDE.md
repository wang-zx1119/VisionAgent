# Developer guide

Use `scripts/build.ps1` on Windows when Node is installed without global npm. Reserve `-Install` for dependency refresh. Run `python -m pytest -q` and the Edge Playwright suite from a separate `DATA_DIR`.

| Extension | Entry point |
| --- | --- |
| Vision tool | Add a Pydantic arguments class and a `Tool` registration in the relevant adapter. Declare modalities and output kinds. Add type and verifier coverage |
| Model | Add its pinned revision, files, checksum and license to `catalog.py`. Integrate loading and telemetry in `local_models.py` |
| Provider | Extend the common provider request and response adapter. Scope vendor options to its verified authority. Test streamed calls, errors and usage |
| Viewer | Route an artifact or result kind in `apps/web/src/viewers.tsx`. Lazy-load heavy renderers, keep originals and download links |
| Workflow | Add definitions in `demo_plans.py` and safe fixture references in `demo_media.py`. Exercise with real outputs via REST and SSE |
| Benchmark | Add a unique catalog case and explicit expected facts or checks. Choose a split before tuning. Use the runner or a registered dataset protocol |
| Scheduler | Update admission policy in `local_models.py`. Compare against fixed LRU, preserve leases and test fallback |
| Verifier | Add a result-kind check in `verification.py`. Distinguish a warning from unusable output and retain evidence |

Architecture entry points are `apps/api/main.py`, `runtime.py`, `graph_engine.py`, `plans.py` and `checkpoints.py`. MCP calls the same tool registry through `visionagent/mcp_server.py`. [Architecture](ARCHITECTURE.md) · [API](API.md)
