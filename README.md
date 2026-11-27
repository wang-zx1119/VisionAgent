<div align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/branding/logo-dark.svg"><img src="docs/assets/branding/logo-light.svg" alt="VisionAgent Studio" width="300"></picture>

### From visual perception to spatial intelligence

Turn natural-language requests into executable graphs for local computer vision and 3D analysis.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-5D82A6?style=flat-square)](docs/DEPLOYMENT.md)
[![TypeScript](https://img.shields.io/badge/TypeScript-Studio-6E6A63?style=flat-square)](apps/web/)
[![CUDA verified](https://img.shields.io/badge/CUDA-RTX%203060-5D82A6?style=flat-square)](docs/BENCHMARK_RESULTS.md)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%2F%20CUDA-6E8B74?style=flat-square)](docs/PERFORMANCE_OPTIMIZATION.md)
[![Version 0.4.0](https://img.shields.io/badge/Version-0.4.0-6E6A63?style=flat-square)](CHANGELOG.md)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-4A6F92?style=flat-square)](LICENSE)

[简体中文](README.zh-CN.md) · [Quick start](#quick-start) · [Architecture](#architecture) · [Benchmark](#benchmark) · [Developer guide](docs/DEVELOPER_GUIDE.md)
</div>

![Porcelain Studio showing a real online segmentation task, the source artifact, mask and measured model usage](docs/assets/screenshots/visual-workspace.webp)

## What you can do

- **Ask for an analysis and inspect every step.** DeepSeek can choose and combine known tools. Workflow Mode runs explicit graphs on the same backend without an API key.
- **Move from images to geometry.** Combine open-label detection, instance masks and relative depth to create a scene cloud or separate PLY files for selected objects.
- **Follow the evidence.** Inspect outputs, resource usage and plan revisions. Resume at a verified checkpoint after an interruption.
- **Choose a measured operating point.** Compare cache policies, quality profiles, CPU and CUDA backends, and labeled visual subsets.

<table>
<tr><td width="50%"><img src="docs/assets/screenshots/spatial-intelligence.webp" alt="Interactive browser viewer showing the reconstructed room cloud"><br><strong>Spatial intelligence</strong> · colored point clouds and per-object artifacts</td>
<td width="50%"><img src="docs/assets/screenshots/workflow-editor.webp" alt="Four-node workflow with dependencies and node details"><br><strong>Execution graph</strong> · dependencies, validation and result files</td></tr>
</table>

<details><summary>See how the agent plans, builds point clouds and recovers</summary>
<p>The sequences use genuine application captures. The tracking still shows the playable result and track IDs from the bundled sample.</p>
<img src="docs/assets/screenshots/tracking.webp" alt="Video workspace tracking the astronaut and cat in the bundled example" width="450">
<img src="docs/assets/demos/agent-run.gif" alt="DeepSeek execution graph and its resulting mask" width="450">
<img src="docs/assets/demos/spatial-run.gif" alt="Depth map and interactive point cloud from the room workflow" width="450">
<img src="docs/assets/demos/recovery.gif" alt="Replan and resource inspector showing actual state" width="450">
</details>

| Domain | Example outputs |
| --- | --- |
| Image | Boxes, instance masks, OCR regions and classes |
| Video | Sampled frames, trajectories, crossing events and time windows |
| Spatial | Depth fields, per-object point clouds, relative measurements and SfM |
| Industrial | Reference feature banks, anomaly scores and heat maps |
| Dataset | Reviewed annotations and COCO or YOLO exports |

## Architecture

![Control plane, typed DAG execution, model lanes, persistent state and tool registry](docs/assets/architecture/system.svg)

The React and TypeScript workspace uses FastAPI and SSE. A typed DAG schedules ready tools across CPU, GPU and API lanes. Artifact digests and planned versions are persisted in SQLite and the filesystem. The MCP entry point uses the same registry. [Module map](docs/ARCHITECTURE.md)

## Benchmark

| Experiment | Measured result |
| --- | --- |
| DeepSeek pilot | 7 of 8 preselected live tasks passed initially. The video task passed after its task budget was corrected |
| Scheduler holdout | 50 local tasks per policy. Resource-aware P95 2,091 ms and LRU P95 3,015 ms. LRU had a slightly lower P50 |
| MobileNetV3 FP32 | ONNX CPU 2.64 ms P50 and CUDA 3.20 ms P50. The CUDA trace includes 122 executed GPU kernels |
| COCO subset | 100 val2017 images. DINO Fast, Balanced and Precise scored 0.378, 0.409 and 0.501 bbox AP across the same eight prompts |
| Industrial subset | 32 MVTec AD bottle test images. Image AUROC 0.990 and mean defect IoU 0.427 |

![MobileNetV3 CPU, CUDA and ONNX median forward latency measured on the same tensor](docs/assets/benchmark/inference.svg)

These measurements have different scopes. The benchmark report preserves timing samples, scoring denominators, unsuccessful cases and exact subset IDs. [Results and commands](docs/BENCHMARK_RESULTS.md) · [Methodology](docs/BENCHMARK_METHODOLOGY.md)

## Quick start

Install uv, Node.js 22.12+ or 20.19+, and PowerShell 7. From the repository root on Windows:

```powershell
.\scripts\setup.ps1 -Profile cuda-low
.\scripts\start.ps1
```

Use `-Profile cpu` on a machine without CUDA. Open [Studio](http://127.0.0.1:8765/), upload `examples/sample.jpg`, and choose **Detect and count** in Workflow Mode. Rebuild the frontend with `.\scripts\build.ps1`. The script supports the project-local npm CLI. [Deployment and diagnostics](docs/DEPLOYMENT.md) · [Prepare all seven demos](docs/DEMO_GUIDE.md)

For Agent Mode, save a DeepSeek or compatible endpoint in Settings and run a capability probe. Enable cloud images only for media you authorize the configured provider to receive. [DeepSeek integration](docs/DEEPSEEK_INTEGRATION.md) · [Model configuration](docs/MODEL_CONFIGURATION.md)

## Extend the project

| Directory | Role |
| --- | --- |
| `apps/web` | Porcelain Studio, viewers and workflow editor |
| `apps/api` | API, SSE, provider settings and benchmark reports |
| `visionagent` | Graph executor, tools, model residency and checkpoints |
| `benchmarks` | Evaluation cases, reproducible runners and measured results |
| `scripts`, `tests` | Setup, platform diagnostics and acceptance checks |

[API](docs/API.md) · [Developer guide](docs/DEVELOPER_GUIDE.md) · [Technical guide](docs/PROJECT_TECHNICAL_GUIDE.md) · [Known limitations](docs/KNOWN_LIMITATIONS.md)

## License and acknowledgements

VisionAgent-owned source is licensed under [Apache-2.0](LICENSE). Models, data, fonts and upstream libraries keep their own terms. Thanks to the maintainers of PyTorch, Transformers, SAM, Depth Anything, MoGe, Supervision, Open3D, COLMAP, ONNX Runtime and React Flow. [License review](docs/LICENSE_REVIEW.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
