# 上游源码调研与复用

## Step 3

| 来源 | 采用 |
| --- | --- |
| [LangGraph 持久化](https://docs.langchain.com/oss/python/langgraph/persistence) | 参考保存执行边界和恢复完成任务写入的语义。本项目利用既有 SQLite 与 Artifact 存储实现 |
| [React Flow 12](https://reactflow.dev/learn/concepts/terms-and-definitions) | 实际使用 `@xyflow/react` 12.10.1，提供节点、边、缩放、平移、选择及 Fit View。拓扑布局和状态详情由项目实现 |
| [ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/) | 实际调用 1.24.4 的 CPU Execution Provider、SessionOptions 和图优化。与 RapidOCR 共用现有 CPU Runtime |
| [Radix Colors](https://www.radix-ui.com/colors/docs/palette-composition/understanding-the-scale) | 参考按背景、边界、交互和对比色分配色阶的原则。Porcelain 色值由本项目的参考方案定义 |
| [react-markdown](https://github.com/remarkjs/react-markdown/tree/10.1.0) | 10.1.0 渲染有限 Markdown 元素，保留文本、列表、代码及报告下载 |
| [Fontsource Newsreader](https://fontsource.org/fonts/newsreader) · [Noto Serif SC](https://fontsource.org/fonts/noto-serif-sc) | 实际构建采用 5.2.10 和 5.2.8 的本地 WOFF2。两份授权文本随静态文件提供 |

## Step 2

| 上游版本 | 实际复用与本项目改动 |
| --- | --- |
| [Transformers 4.57.6](https://github.com/huggingface/transformers/tree/753d61104116eefc8ffc977327b441ee0c8d599f) | 调用 `models/grounding_dino`、`sam2`、`depth_anything` 和 `rt_detr_v2` 的模型、处理器及后处理。本项目负责权重校验、受控提示、统一坐标和 Artifact |
| [Supervision 0.26.1](https://github.com/roboflow/supervision/tree/7ecfc9f475f602d3068394bd9417c8609b4b7b20) | `supervision/tracker/byte_tracker` 和 Detections，项目新增事件、计数、时间窗及 FFmpeg 输出 |
| [Open3D 0.19.0](https://github.com/isl-org/Open3D/tree/1e7b17438687a0b0c1e5a7187321ac7044afe275) | `geometry.PointCloud`、点云过滤、轴对齐包围盒和 PLY I/O |
| [COLMAP 3.13.0](https://github.com/colmap/colmap/tree/0b31f98133b470eae62811b557dc2bcff1e4f9a5) | `pycolmap` 的 FeatureExtraction、Exhaustive Matching 和 Incremental Mapping，本项目新增有界输入、统计和 PLY |
| [MoGe 源码](https://github.com/microsoft/MoGe/tree/74fbce054ebed49800de42d0ad0e83495065719a) | 调用 `moge/model/v2.py` 的安全权重加载与推理，以及 [utils3d-moge](https://github.com/EasternJournalist/utils3d-moge/tree/62f09d58509485564e24d5d9f6aac9ee9ebc0c37) 的几何实现。安装脚本只装 v2 所需代码路径 |
| [RapidOCR](https://github.com/RapidAI/RapidOCR) | 通过 `rapidocr-onnxruntime==1.4.4` 使用 PP-OCR 检测和识别权重及 CPU ONNX Runtime |

Torchvision 继续使用 Step 1 固定源码版本，扩展使用 MobileNetV3 Small 和 Keypoint R-CNN。工业检测使用 MobileNet 中低层特征、PatchCore 风格的正常补丁近邻评分及 OpenCV 热力图，避免引入 Anomalib 的完整训练栈。用户审核、COCO/YOLO 导出和 Studio 查看器由本项目实现。未引入 Ultralytics 运行时及其权重。各模型权重仓库、提交与校验见 `visionagent/catalog.py`。

## Step 1 调研

调研于 2026-11-26 进行。候选的 SHA 固定了所读源码。第一阶段的直接复用集中于推理和媒体库，通过发行包导入公开 API。工具协议、工作流、任务 API 和 Studio 为本项目实现。

| 仓库及版本 | 阅读的源码 | 选择 |
| --- | --- | --- |
| [VideoXAgent](https://github.com/go-agent-x/VideoXAgent/tree/c7076397fb89ef5819085e144ad8454dabe2430d) · Apache-2.0 · 2026-10-12 | `create_deep_agent.py`、`_base/server_framework.py`、`_base/tool_registry.py`、`tools/media/spatial-crop-mcp/server.py`、`scripts/mcp_runtime.py` 及评测入口 | 重点评估了 Deep Agents、MCP 服务注册、裁剪和离线权重配置。其模型 profile 和 Bash 安装长于处理长视频多服务工作流。Windows 优先、轻量部署和本地数据库需求推动了本项目的独立受控执行循环。MCP 服务结构留作后续接入参考 |
| [LandingAI VisionAgent](https://github.com/landing-ai/vision-agent/tree/545651c8899a81f49fbfa2fac797111e5f0a6be3) · Apache-2.0 · 2025-08-19 | `vision_agent/agent/vision_agent_planner_v2.py`、`vision_agent_coder_v2.py`、`tools/planner_v3_tools.py` | 参考了规划、反馈、工具描述和结果反思。源码通过 CodeInterpreter 执行规划器生成的代码，仓库已标记弃用。本项目基于 Pydantic 与 Function Calling 约束工具执行 |
| [Gemma4-Visual-Agent](https://github.com/PromtEngineer/Gemma4-Visual-Agent/tree/a57f4faa75ba7bdd88608df487d8d62359be2c22) · 2026-04-06 | `agent.py` 的 `agent_plan`、`agent_execute`、惰性模型加载和视觉工具，另看 Studio 入口 | 工作台和局部验证设计参考。固定快照未见顶层许可证，未移植源码及模型 |
| [VisProg](https://github.com/allenai/visprog/tree/9626868c0d1007c41d8f210fe99f5c1facc3325f) · Apache-2.0 · 2024-08-26 | `engine/utils.py`、`engine/step_interpreters.py` | 检查了程序步骤共享状态、解释器注册和中间可视化。现有脚本与任务及模型族耦合，保留组合式执行思路 |
| [MATA](https://github.com/datamata-io/mata/tree/53af35ae6fd67a811a77f326f9bd3ad89682d77e) · Apache-2.0 · 2026-11-07 | `src/mata/core/graph/scheduler.py`、模型适配目录和许可证 | 图调度与模型适配作为 Step 2 扩展参考。Step 1 使用有限轮次的迭代执行 |
| [torchvision](https://github.com/pytorch/vision/tree/8ac84ee75afb1c327902156b5336f56ad63b7e2f) · BSD-3-Clause · v0.25.0 | `torchvision/models/detection/ssdlite.py`、COCO 类别元数据、权重 URL 与训练配方 | **实际复用** SSDLite 实例化、MobileNetV3 特征提取、预处理、预测和后处理。项目新增适配、设备管理与输出映射 |
| [OpenCV](https://github.com/opencv/opencv/tree/b4c5ec4042) · Apache-2.0 · wheel 内置版本 `4.13.0-1-gb4c5ec4042` | `VideoCapture`、FFmpeg 后端和色彩转换，通过 `opencv-python-headless==4.13.0.92` | **实际复用** 本地视频解码、位置读取、寻帧和 BGR 转 RGB。Windows wheel 实测 MP4 解码 |
| [Pillow](https://github.com/python-pillow/Pillow/tree/13.0.0) · MIT-CMU · 12.1.1 | `Image`、`ImageOps`、`ImageDraw` | **实际复用** 图像格式验证、方向校正、缩放、裁剪、编码和检测框绘制 |

[Ultralytics](https://github.com/ultralytics/ultralytics) 是 AGPL-3.0 / 商业双授权候选，纳入部署会增加发布和权重条款的单独审查工作。此阶段采用带官方 Windows CPU/CUDA 发行的 torchvision SSDLite。Supervision 的可视化能力与本阶段 Pillow 绘制重叠。Grounded-SAM-2、Depth Anything、MoGe、Open3D、COLMAP、PaddleOCR、Anomalib 和 FiftyOne 保留为后续阶段候选，本次未做逐项安装及许可验收。

PyTorch Windows 实测 `2.10.0+cu128`，构建源码版本 `449b1768410104d3ed79d3bcfe4ba1d65c7f22c0`，CUDA wheel 运行时 12.8。OpenCV headless 使用其编解码实现，默认不需要图形桌面依赖。媒体素材和模型权重的条款见 [第三方清单](../THIRD_PARTY_NOTICES.md)。

## Step 4 验证来源

DeepSeek 官方 Flash 文档提供流式工具、思考回放、图像输入和费用口径。ONNX Runtime 官方 CUDA EP 文档提供 DLL 与 I/O Binding 行为。COCO、LVIS、MOT17、Middlebury 与 MVTec 只在本机使用上游标注及媒体。GitHub README 设计研究和来源清单单独记录。 [DeepSeek 兼容](DEEPSEEK_INTEGRATION.md) · [评估方法](BENCHMARK_METHODOLOGY.md) · [README 研究](README_DESIGN.md)
