<div align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/branding/logo-dark.svg"><img src="docs/assets/branding/logo-light.svg" alt="VisionAgent Studio" width="336"></picture>

### From visual perception to spatial intelligence.

An agentic visual workspace for multimodal reasoning, computer vision, and 3D spatial understanding.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-5D82A6?style=flat-square)](docs/DEPLOYMENT.md)
[![TypeScript 5.9](https://img.shields.io/badge/TypeScript-5.9-6E6A63?style=flat-square)](apps/web/package.json)
[![CUDA verified](https://img.shields.io/badge/CUDA-RTX%203060-5D82A6?style=flat-square)](docs/BENCHMARK_RESULTS.md)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%2F%20CUDA-6E8B74?style=flat-square)](docs/PERFORMANCE_OPTIMIZATION.md)
[![Version 0.4.0](https://img.shields.io/badge/Version-0.4.0-6E6A63?style=flat-square)](CHANGELOG.md)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-4A6F92?style=flat-square)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

[Quick start](#quick-start) · [Architecture](#architecture) · [Benchmark](#benchmark) · [Developer guide](docs/DEVELOPER_GUIDE.md)
</div>

![VisionAgent Studio running local object detection with the result overlay, tool trace, and analysis report](docs/assets/screenshots/workspace-en.webp)

*VisionAgent Studio on Windows, showing a local detection run on the bundled sample.*

## ✨ Highlights

- **Autonomous planning.** DeepSeek builds and revises a typed execution graph from a visual request. Workflow Mode runs explicit graphs with the same tools locally.
- **Spatial intelligence.** Combine detection, instance masks and depth into colored point clouds, individual PLY files and relative relationships. Use multiple views for sparse reconstruction.
- **Resource-aware inference.** The scheduler manages model residency, cache reuse and VRAM budgets on a consumer GPU.
- **Verification and recovery.** Inspect tool evidence, revise failed parts of the graph and resume from stored checkpoints.
- **A visual IDE with reproducible results.** Inspect artifacts, graphs, GPU telemetry and measured results inside the Porcelain workspace. The benchmark reports include fixed cases, raw evidence and ablations.

## 🎬 See VisionAgent in action

<table>
<tr><td width="50%"><img src="docs/assets/screenshots/spatial-intelligence.webp" alt="Interactive browser viewer showing the reconstructed room cloud"><br><strong>Spatial intelligence</strong> · colored point clouds and per-object artifacts</td>
<td width="50%"><img src="docs/assets/screenshots/workflow-editor.webp" alt="Four-node workflow with dependencies and node details"><br><strong>Execution graph</strong> · dependencies, validation and result files</td></tr>
</table>

<details><summary>View agent execution, tracking, recovery and runtime telemetry</summary>
<p>These captures show the online Agent, spatial workflow, tracking, fault recovery and measured results in Studio.</p>
<img src="docs/assets/screenshots/visual-workspace.webp" alt="Online Agent running instance segmentation" width="450">
<img src="docs/assets/screenshots/tracking.webp" alt="Video workspace tracking the astronaut and cat in the bundled example" width="450">
<img src="docs/assets/demos/agent-run.gif" alt="DeepSeek execution graph and its resulting mask" width="450">
<img src="docs/assets/demos/spatial-run.gif" alt="Depth map and interactive point cloud from the room workflow" width="450">
<img src="docs/assets/demos/recovery.gif" alt="Replan and resource inspector showing actual state" width="450">
<img src="docs/assets/screenshots/resources.webp" alt="Resource inspector showing model residency and scheduler telemetry" width="450">
<img src="docs/assets/screenshots/benchmark.webp" alt="Benchmark Viewer showing measured runs and report downloads" width="450">
</details>

## 🧊 Core capabilities

| Domain | Example outputs |
| --- | --- |
| Image | Open-vocabulary detection, instance masks, OCR, classification and pose |
| Video | Sampled frames, tracking, crossing counts, time windows and semantic summaries |
| Spatial | Depth fields, per-object point clouds, relative measurements and SfM |
| Industrial | Reference feature banks, anomaly scores and heat maps |
| Dataset | Reviewed annotations and COCO or YOLO exports |

## Architecture

![Control plane, typed DAG execution, model lanes, persistent state and tool registry](docs/assets/architecture/system.svg)

The React and TypeScript workspace uses FastAPI and SSE. A typed DAG schedules ready tools across CPU, GPU and API lanes. Artifact digests and planned versions are persisted in SQLite and the filesystem. The MCP entry point uses the same registry. [Module map](docs/ARCHITECTURE.md)

## Benchmark

| Experiment | Measured result |
| --- | --- |
| DeepSeek pilot | 7/8 preselected live tasks passed initially. P50/P95 were 16.61/32.36 s. The video task passed a separate retest with a higher task budget |
| Scheduler holdout | 50 local tasks per policy. Resource-aware / LRU P95 was 2,091 / 3,015 ms. LRU had the lower P50 |
| Model cache and VRAM | Resource-aware / LRU had 40/40 and 22/40 eligible warm hits and 1,758.06 / 1,751.10 MiB peak allocated |
| MobileNetV3 FP32 | ORT CPU / CUDA median forward latency was 2.635 / 3.195 ms, and 2.957 ms with CUDA device binding. The CUDA trace recorded 122 kernels |
| COCO subset | 100 val2017 images. DINO Fast, Balanced and Precise scored 0.378, 0.409 and 0.501 bbox AP across the same eight prompts |
| Industrial subset | 32 MVTec AD bottle test images. Image AUROC 0.990 and mean defect IoU 0.427 |
| Checkpoint recovery | After interrupting the API process, resume ran the two remaining nodes. A fresh graph ran all three |
| Verifier ablation | An injected invalid video timestamp failed with schema validation and with vision validation. Validation plus repair completed the run |

![MobileNetV3 CPU, CUDA and ONNX median forward latency measured on the same tensor](docs/assets/benchmark/inference.svg)

The 60-case suite has an eight-task live pilot. The scheduler measures end-to-end local tasks and the ONNX test measures a single exported model forward pass. The benchmark report preserves timing samples, scoring denominators, unsuccessful cases and exact subset IDs. [Results and commands](docs/BENCHMARK_RESULTS.md) · [Methodology](docs/BENCHMARK_METHODOLOGY.md) · [Ablation study](docs/ABLATION_STUDY.md)

## Quick start

Install uv, Node.js 22.12+ or 20.19+, and PowerShell 7. From the repository root on Windows:

```powershell
.\scripts\setup.ps1 -Profile cuda-low
.\scripts\start.ps1
```

Use `-Profile cpu` on a machine without CUDA. Open [Studio](http://127.0.0.1:8765/), upload `examples/sample.jpg`, and choose **Detect and count** in Workflow Mode. Rebuild the frontend with `.\scripts\build.ps1`. The script supports the project-local npm CLI. [Deployment and diagnostics](docs/DEPLOYMENT.md) · [Prepare all seven demos](docs/DEMO_GUIDE.md)

## 🧩 Model configuration

For Agent Mode, save a DeepSeek or compatible endpoint in Settings and run a capability probe. Enable cloud images only for media you authorize the configured provider to receive. [DeepSeek integration](docs/DEEPSEEK_INTEGRATION.md) · [Model configuration](docs/MODEL_CONFIGURATION.md)

## 📚 Documentation

[API](docs/API.md) · [Developer guide](docs/DEVELOPER_GUIDE.md) · [Technical guide](docs/PROJECT_TECHNICAL_GUIDE.md) · [Security review](docs/SECURITY_REVIEW.md)

## Project structure

| Directory | Role |
| --- | --- |
| `apps/web` | Porcelain Studio, viewers and workflow editor |
| `apps/api` | API, SSE, provider settings and benchmark reports |
| `visionagent` | Graph executor, tools, model residency and checkpoints |
| `benchmarks` | Evaluation cases, reproducible runners and measured results |
| `scripts`, `tests` | Setup, platform diagnostics and acceptance checks |

## 🔎 Known limitations

The live evaluation covers a small pilot. Single-view depth and geometry carry scale uncertainty. Windows CPU and CUDA setups were tested locally. Linux, Docker and GitHub CI are listed as unverified in Step 4. [Known limitations](docs/KNOWN_LIMITATIONS.md) · [Step 4 acceptance](docs/STEP4_ACCEPTANCE.md)

## License and acknowledgements

VisionAgent-owned source is licensed under [Apache-2.0](LICENSE). Models, data, fonts and upstream libraries keep their own terms. Thanks to the maintainers of PyTorch, Transformers, SAM, Depth Anything, MoGe, Supervision, Open3D, COLMAP, ONNX Runtime and React Flow. [License review](docs/LICENSE_REVIEW.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
