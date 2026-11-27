<div align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/branding/logo-dark.svg"><img src="docs/assets/branding/logo-light.svg" alt="VisionAgent Studio" width="300"></picture>

### 从视觉感知，到空间理解

把自然语言请求转成可检查、可恢复的执行图，在本地完成视觉与三维分析。

[![Python 3.12](https://img.shields.io/badge/Python-3.12-5D82A6?style=flat-square)](docs/DEPLOYMENT.md)
[![TypeScript](https://img.shields.io/badge/TypeScript-Studio-6E6A63?style=flat-square)](apps/web/)
[![CUDA 已实测](https://img.shields.io/badge/CUDA-RTX%203060-5D82A6?style=flat-square)](docs/BENCHMARK_RESULTS.md)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%2F%20CUDA-6E8B74?style=flat-square)](docs/PERFORMANCE_OPTIMIZATION.md)
[![版本 0.4.0](https://img.shields.io/badge/Version-0.4.0-6E6A63?style=flat-square)](CHANGELOG.md)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-4A6F92?style=flat-square)](LICENSE)

[English](README.md) · [快速启动](#快速启动) · [架构](#架构) · [实测](#实测) · [开发者指南](docs/DEVELOPER_GUIDE.md)
</div>

![Porcelain Studio 在线任务正在展示猫的实例掩码、产物和模型用量](docs/assets/screenshots/visual-workspace.webp)

## 实际如何工作

- **把请求变成执行图。** DeepSeek 可选择工具、连接产物并根据失败重写受影响分支。Workflow Mode 可离线运行同一组工具。
- **从像素到几何。** 检测、分割、相对深度和三维反投影可以组合。每个实例保留独立 PLY 和相对位置。
- **让过程可复查。** 工作区保留工具结果、核验依据、计划版本、资源状态、在线用量和恢复检查点。
- **以实测做取舍。** 消费级 GPU 上比较过三种调度策略，也用有标注的真实数据比较过三档分辨率。

<table>
<tr><td width="50%"><img src="docs/assets/screenshots/spatial-intelligence.webp" alt="室内彩色点云和产物"><br><strong>空间分析</strong> · 点云和实例产物</td>
<td width="50%"><img src="docs/assets/screenshots/workflow-editor.webp" alt="室内任务的执行图和节点详情"><br><strong>执行图</strong> · 可查依赖、耗时和结果</td></tr>
</table>

<details><summary>观看在线规划、点云生成和任务恢复</summary>
<p>这些动图来自真实应用截图。视频图使用仓库自带样例，展示可播放的结果及轨迹编号。</p>
<img src="docs/assets/screenshots/tracking.webp" alt="仓库自带示例中人物和猫的轨迹编号与视频查看器" width="450">
<img src="docs/assets/demos/agent-run.gif" alt="DeepSeek 计划与分割结果" width="450">
<img src="docs/assets/demos/spatial-run.gif" alt="室内深度图与交互式点云" width="450">
<img src="docs/assets/demos/recovery.gif" alt="重规划和资源检查" width="450">
</details>

| 方向 | 工具与产物 |
| --- | --- |
| 图像 | 目标检测、开放词汇、分割、OCR、分类、姿态 |
| 视频 | 采样、追踪、跨线计数、时间窗口、语义摘要 |
| 空间 | 相对深度、点云、单视角几何、多视角 SfM |
| 质检 | 正常补丁特征库、异常评分、缺陷热力图 |
| 数据集 | 自动标注、人工审核及 COCO、YOLO 导出 |

## 架构

![VisionAgent 控制层、运行时、模型、执行资源与本地存储的数据流](docs/assets/architecture/system.svg)

React 与 TypeScript 提供工作区，FastAPI 和 SSE 提供会话和事件接口。执行器按拓扑依赖推进，控制并行资源及预算。SQLite 保存计划与节点状态，本地文件保存校验过的视觉产物。MCP 使用同一工具注册表。 [模块说明](docs/ARCHITECTURE.md)

## 实测

| 对照 | 本机证据 |
| --- | --- |
| DeepSeek 在线试跑 | 预先选择 8 个任务，首次通过 7 个。视频失败在调整任务预算后通过 |
| RTX 3060 调度 | 50 项每组，Resource-aware、LRU 的 P95 分别为 2091、3015 ms。LRU 的 P50 略低 |
| MobileNetV3 FP32 | ORT CPU / CUDA P50 为 2.64 / 3.20 ms。CUDA trace 记录 122 个 GPU 算子执行 |
| COCO | 100 张验证图，DINO 八类固定提示的 Fast / Balanced / Precise bbox AP 为 0.378 / 0.409 / 0.501 |
| 工业异常 | MVTec AD 的 32 张 bottle 测试图，图像 AUROC 0.990，缺陷平均 IoU 0.427 |

![同输入的推理后端中位耗时](docs/assets/benchmark/inference.svg)

这些数据对应明确的本机样本和条件。查看失败记录、样本范围及原始测量。 [基准结果](docs/BENCHMARK_RESULTS.md) · [评分方法](docs/BENCHMARK_METHODOLOGY.md)

## 快速启动

需要 Node.js 22.12+ 或 20.19+、uv 和 PowerShell 7。Windows 从仓库根目录运行：

```powershell
.\scripts\setup.ps1 -Profile cuda-low
.\scripts\start.ps1
```

没有 CUDA 时使用 `-Profile cpu`。打开 [本地 Studio](http://127.0.0.1:8765/)，上传 `examples/sample.jpg`，选择 Workflow 下的 Detect and count，或点击检测快捷入口。前端改动后执行 `.\scripts\build.ps1`，即使系统无全局 npm 也可走项目 CLI。 [部署与诊断](docs/DEPLOYMENT.md) · [七个示例](docs/DEMO_GUIDE.md)

在 Settings 配置经授权的 DeepSeek 或兼容端点即可使用 Agent。Cloud Images 是选定图片及采样帧发送的开关。 [DeepSeek 接入](docs/DEEPSEEK_INTEGRATION.md) · [模型配置](docs/MODEL_CONFIGURATION.md)

## 代码与扩展

| 目录 | 职责 |
| --- | --- |
| `apps/web` | Porcelain Studio、视图与工作流图 |
| `apps/api` | REST、SSE、设置与报告接口 |
| `visionagent` | DAG、模型、校验、调度与存储 |
| `benchmarks` | 固定任务、评估脚本、原始结果 |
| `scripts`、`tests` | 安装、运行和验收 |

[接口](docs/API.md) · [项目技术指南](docs/PROJECT_TECHNICAL_GUIDE.md) · [安全审查](docs/SECURITY_REVIEW.md) · [已知限制](docs/KNOWN_LIMITATIONS.md)

## 许可证与致谢

VisionAgent 自主开发源码采用 [Apache-2.0](LICENSE)。模型权重、测试数据、字体和上游代码遵循各自的授权。感谢 PyTorch、Transformers、SAM、Depth Anything、MoGe、Supervision、Open3D、COLMAP、ONNX Runtime 和 React Flow 的维护者。 [许可证审查](docs/LICENSE_REVIEW.md) · [第三方清单](THIRD_PARTY_NOTICES.md)
