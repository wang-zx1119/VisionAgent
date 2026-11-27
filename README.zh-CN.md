<div align="center">
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/branding/logo-dark.svg"><img src="docs/assets/branding/logo-light.svg" alt="VisionAgent Studio" width="336"></picture>

### 从视觉感知到空间智能。

面向多模态推理、计算机视觉与三维空间理解的智能体工作区。

[![Python 3.12](https://img.shields.io/badge/Python-3.12-5D82A6?style=flat-square)](docs/DEPLOYMENT.md)
[![TypeScript 5.9](https://img.shields.io/badge/TypeScript-5.9-6E6A63?style=flat-square)](apps/web/package.json)
[![CUDA 已实测](https://img.shields.io/badge/CUDA-RTX%203060-5D82A6?style=flat-square)](docs/BENCHMARK_RESULTS.md)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%2F%20CUDA-6E8B74?style=flat-square)](docs/PERFORMANCE_OPTIMIZATION.md)
[![版本 0.4.0](https://img.shields.io/badge/Version-0.4.0-6E6A63?style=flat-square)](CHANGELOG.md)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-4A6F92?style=flat-square)](LICENSE)

[English](README.md) | **简体中文**

[快速启动](#快速启动) · [架构](#架构) · [实测](#实测) · [开发者指南](docs/DEVELOPER_GUIDE.md)
</div>

![VisionAgent Studio 本地目标检测，展示结果叠加图、工具执行记录与分析报告](docs/assets/screenshots/workspace-en.webp)

*Windows 上的 VisionAgent Studio 使用仓库附带样例完成本地目标检测。*

## ✨ 技术亮点

- **自主规划。** DeepSeek 将视觉请求转为可修订的类型化执行图。工作流模式使用同一组工具在本地运行显式执行图。
- **空间智能。** 结合目标检测、实例掩码和深度，生成彩色点云、独立 PLY 文件及相对空间关系。支持多视角稀疏重建。
- **资源感知推理。** 调度器在消费级 GPU 上管理模型驻留、缓存复用和显存预算。
- **核验与恢复。** 检查工具执行证据，修订失败分支，并从已保存的检查点继续任务。
- **可复现实验与专业工作区。** 在 Porcelain 工作区检查产物、执行图、GPU 遥测与实测数据。基准报告附有固定用例、原始证据和消融实验。

## 🎬 实际演示

<table>
<tr><td width="50%"><img src="docs/assets/screenshots/spatial-intelligence.webp" alt="室内彩色点云和产物"><br><strong>空间分析</strong> · 点云和实例产物</td>
<td width="50%"><img src="docs/assets/screenshots/workflow-editor.webp" alt="室内任务的执行图和节点详情"><br><strong>执行图</strong> · 可查依赖、耗时和结果</td></tr>
</table>

<details><summary>查看智能体执行、视频追踪、任务恢复和资源遥测</summary>
<p>这些素材来自 Studio 实际运行，包含在线 Agent、空间工作流、追踪、故障恢复和基准结果。</p>
<img src="docs/assets/screenshots/visual-workspace.webp" alt="在线 Agent 运行实例分割" width="450">
<img src="docs/assets/screenshots/tracking.webp" alt="仓库自带示例中人物和猫的轨迹编号与视频查看器" width="450">
<img src="docs/assets/demos/agent-run.gif" alt="DeepSeek 计划与分割结果" width="450">
<img src="docs/assets/demos/spatial-run.gif" alt="室内深度图与交互式点云" width="450">
<img src="docs/assets/demos/recovery.gif" alt="重规划和资源检查" width="450">
<img src="docs/assets/screenshots/resources.webp" alt="资源检查器中的模型驻留与调度遥测" width="450">
<img src="docs/assets/screenshots/benchmark.webp" alt="基准查看器中的实测结果和报告下载" width="450">
</details>

## 🧊 核心能力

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
| DeepSeek 在线试跑 | 预选 8 项首次通过 7 项，P50/P95 为 16.61/32.36 秒。视频任务提高预算后单独复测通过 |
| RTX 3060 调度 | 每组 50 项。Resource-aware / LRU 的 P95 为 2,091 / 3,015 ms。LRU 的 P50 更低 |
| 模型缓存与显存 | Resource-aware / LRU 热缓存命中 40/40 与 22/40，峰值显存分配 1,758.06 / 1,751.10 MiB |
| MobileNetV3 FP32 | ORT CPU / CUDA 前向 P50 为 2.635 / 3.195 ms，CUDA 设备绑定为 2.957 ms。CUDA 跟踪记录 122 个内核 |
| COCO | 100 张验证图，DINO 八类固定提示的 Fast / Balanced / Precise bbox AP 为 0.378 / 0.409 / 0.501 |
| 工业异常 | MVTec AD 的 32 张 bottle 测试图，图像 AUROC 0.990，缺陷平均 IoU 0.427 |
| 检查点恢复 | 中断 API 进程后从检查点继续，只运行剩余两节点。新建图运行全部三节点 |
| 核验消融 | 注入无效视频时间戳后，Schema 核验和视觉核验均失败，加入修复后任务完成 |

![同输入的推理后端中位耗时](docs/assets/benchmark/inference.svg)

60 条固定用例中，在线试跑覆盖 8 条。调度对比记录本地端到端任务耗时，ONNX 测量单个导出模型的前向耗时。 [基准结果](docs/BENCHMARK_RESULTS.md) · [评分方法](docs/BENCHMARK_METHODOLOGY.md) · [消融实验](docs/ABLATION_STUDY.md)

## 快速启动

需要 Node.js 22.12+ 或 20.19+、uv 和 PowerShell 7。Windows 从仓库根目录运行：

```powershell
.\scripts\setup.ps1 -Profile cuda-low
.\scripts\start.ps1
```

没有 CUDA 时使用 `-Profile cpu`。打开 [本地 Studio](http://127.0.0.1:8765/)，上传 `examples/sample.jpg`，选择 Workflow 下的 Detect and count，或点击检测快捷入口。前端改动后执行 `.\scripts\build.ps1`，即使系统无全局 npm 也可走项目 CLI。 [部署与诊断](docs/DEPLOYMENT.md) · [七个示例](docs/DEMO_GUIDE.md)

## 🧩 模型配置

在设置中配置经授权的 DeepSeek 或兼容端点即可使用 Agent。Cloud Images 是选定图片及采样帧发送的开关。 [DeepSeek 接入](docs/DEEPSEEK_INTEGRATION.md) · [模型配置](docs/MODEL_CONFIGURATION.md)

## 📚 文档

[接口](docs/API.md) · [开发者指南](docs/DEVELOPER_GUIDE.md) · [项目技术指南](docs/PROJECT_TECHNICAL_GUIDE.md) · [安全审查](docs/SECURITY_REVIEW.md)

## 项目结构

| 目录 | 职责 |
| --- | --- |
| `apps/web` | Porcelain Studio、视图与工作流图 |
| `apps/api` | REST、SSE、设置与报告接口 |
| `visionagent` | DAG、模型、校验、调度与存储 |
| `benchmarks` | 固定任务、评估脚本、原始结果 |
| `scripts`、`tests` | 安装、运行和验收 |

## 🔎 已知限制

在线评估覆盖小规模试跑。单视角深度和三维几何存在尺度不确定性。Windows CPU 和 CUDA 已在本地验证。Step 4 记录中的 Linux、Docker 和 GitHub CI 尚待验证。 [已知限制](docs/KNOWN_LIMITATIONS.md) · [Step 4 验收](docs/STEP4_ACCEPTANCE.md)

## 许可证与致谢

VisionAgent 自主开发源码采用 [Apache-2.0](LICENSE)。模型权重、测试数据、字体和上游代码遵循各自的授权。感谢 PyTorch、Transformers、SAM、Depth Anything、MoGe、Supervision、Open3D、COLMAP、ONNX Runtime 和 React Flow 的维护者。 [许可证审查](docs/LICENSE_REVIEW.md) · [第三方清单](THIRD_PARTY_NOTICES.md)
