# DeepSeek integration

Set the planner and optional vision endpoint to `https://api.deepseek.com` and `deepseek-flash`. On Windows, Studio reads the saved API key through the current user's DPAPI context. The Settings GET response reports the presence of a key and the endpoint configuration. Switching endpoint authority requires a replacement key or explicit clearing.

The provider adds DeepSeek's thinking switch only on the official authority. Ordinary planning uses non-thinking unless enabled in Settings. A thinking tool conversation keeps `reasoning_content` in memory between tool calls. The string is excluded from visible streamed text, persistence, budget records and normal object representation. The compatibility suite checks IDs across fragmented tool calls and handles redacted 400, 401, 402, 429 and 503 responses. [Official thinking protocol](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)

The planner sends a compact, reachable tool catalog and session-scoped attachment IDs. Validated plans execute the same local tools used by Workflow Mode. Outputs pass the configured verifier, after which DeepSeek can stream a summary from bounded structured observations. Image and frame transfer require the saved cloud-images consent. Semantic review can use a bounded image and structured findings. [Official vision input format](https://api-docs.deepseek.com/zh-cn/guides/vision/)

## Live checks

```powershell
.venv/Scripts/python.exe -m uvicorn scripts.step4_online_app:app --host 127.0.0.1 --port 8772
.venv/Scripts/python.exe -m scripts.verify_online --url http://127.0.0.1:8772 --probe-extras --run-agent
.venv/Scripts/python.exe -m benchmarks.followup --url http://127.0.0.1:8772
```

The experiment app reads the existing project's authorized settings once and uses a separate task database. The ledger applies the combined 30 CNY ceiling across planner and vision calls. It subdivides pilot, benchmark, ablation and debug allowances. Every request reserves missed-cache input and maximum output at peak prices. Metered requests use returned cache hit and completion counts. Interrupted calls keep their reservation. Reasoning tokens are a subset of completion tokens. [Official pricing](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)

Real checks exercised text, streaming Function Calling, vision, two-round thinking tools, structured planning, video semantics, a browser session, a crop failure and a follow-up using a prior depth field. [Benchmark evidence](BENCHMARK_RESULTS.md) · [Cost record](API_COST_REPORT.md)
