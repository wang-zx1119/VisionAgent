# Step 2 验收记录

日期为 2026-11-26。Windows 本地视觉能力、工作台与六类实际工作流已通过。在线 LLM/VLM 尚无项目凭证，实际在线编排与视觉语义调用待验收。

## 环境与基础回归

Windows 11，Intel Core i7-12700H，RTX 3060 Laptop 6144 MiB，驱动 610.60。Python 3.12.16，PyTorch 2.10.0+cu128，torchvision 0.25.0，CUDA 12.8。运行在项目独立虚拟环境。

Step 1 的 SSDLite 在 CPU 和 CUDA 都检出了人和猫。Stage 2 回归运行的三次预热后测量为 CPU 70.23–92.71 ms、CUDA 65.69–101.85 ms，CUDA 张量峰值 51.5 MiB。复测与浏览器验收同一时段运行，延迟与负载相关。上传、抽帧、任务取消、事件重播和结果下载均保留。

## 模型实测

源图为 960×480，设备为 `cuda:0`，该表为 FP32。冷加载指模型切入所用的时间，模型时间包含处理器和后处理。显存为 PyTorch 分配与缓存保留峰值，单位 MiB。

| 模型 | 实际输出 | 冷加载 ms | 第二次推理 ms | 分配 / 保留 |
| --- | --- | ---: | ---: | ---: |
| RT-DETRv2 R18 | 5 个候选框，含人、猫和其他低阈值候选 | 6,312.01 | 89.99 | 184.58 / 264 |
| Grounding DINO Tiny | 指定 person / cat 得到 2 框 | 3,444.46 | 292.57 | 1,334.38 / 1,416 |
| SAM 2.1 Hiera Tiny | 框提示生成 1 个掩码 | 501.08 | 125.43 | 578.53 / 900 |
| Depth Anything V2 Small | 960×480 相对逆深度 | 457.66 | 167.09 | 456.05 / 628 |
| MoGe-2 ViT-B Normal | 115,200 点、460,800 有效像素及估计内参 | 2,671.81 | 294.44 | 882.43 / 1,070 |
| MobileNetV3 Small | ImageNet Top-5 | 173.88 | 24.18 | 163.56 / 260 |
| Keypoint R-CNN | 1 人的 COCO 关节点 | 1,383.63 | 51.40 | 537.10 / 660 |

启用混合精度后 SAM、Depth Anything 和 MoGe 均实际运行。Grounding DINO 在末轮室内四类别演示中的分配峰值为 1,515.62 MiB，缓存保留峰值为 1,618 MiB。以上模型未触发 CPU 回退。另测了 Depth Anything 与 MobileNet 的直接 CPU 调用。RapidOCR 使用 CPU ONNX Runtime，双语测试识别出「视觉检测 质量检验」和「VISION TEST 2026」。SAM 点提示产生 181,014 像素掩码，Open3D 二次读取 PLY 验证包含 120,827 点。 [FP32 实测数据](step2-evidence-models.json) · [混合精度实测](step2-evidence-mixed.json) · [CPU 实测](step2-evidence-cpu.json)

## 六类综合工作流

工作流明确标记为本地编排，浏览器和 REST 两条链路均执行真实模型及算法。

| 工作流 | 实测结果 |
| --- | --- |
| 开放词汇与实例分割 | 检出人、猫各 1 个。输出 2 个独立掩码、面积、COCO RLE 和交互检测框 |
| 交通追踪 | 8 秒真实短片，得到 1 条稳定车辆轨迹和 1 次去重跨线，按方向记录。Edge 播放 H.264 标注视频 |
| 室内空间 | 沙发、椅子、灯、桌子各 1 个。生成 4 个实例掩码、相对深度、120,827 点彩色场景、实例包围盒与相对远近 |
| 多视角重建 | Gerrard Hall 5 张实拍图全部注册。CPU PyCOLMAP 三角化 1,760 点，平均重投影误差 0.237 px |
| 工业质检 | 3 张合成正常参考拟合补丁特征库。留出的 2 张测试图中定位 1 张带合成缺陷的图，生成热力图与 CSV |
| 自动化标注 | 两张图共 4 个自动实例，完成样本审核和浏览器 ZIP 下载。程序校验 COCO 与 YOLO 的检测和分割四种导出 |

室内反投影及 SfM 均为未标定尺度。MoGe 提供学习式估计尺度。 [空间几何说明](SPATIAL_GEOMETRY.md) · [六类工作流原始证据](step2-evidence-workflows.json)

## 自动化、界面与部署

- Python pytest 19 项通过，保留了 Step 1 的 12 项核心覆盖，并增加了逆深度、RLE、跨线、数据集、持久化和 DPAPI 安全验证。MCP 客户端通过 stdio 完成工具发现及真实图像元数据调用。
- Edge Playwright 11 项通过。覆盖浅色、深色、窄窗口、标签、文件、任务历史、6 类工作流、深度拾取、WebGL 交互及 ZIP 下载。
- TypeScript 和 Vite 生产构建通过。Three.js 约 511 kB 的按需模块有 Vite 体积提示。npm 审计返回 0 个已知漏洞。
- 截图位于 `var/step2-screens/`。包括 `home-light.png`、`home-dark.png`、`image-detection.png`、`segmentation.png`、`traffic.png`、`depth.png`、`point-cloud.png`、`reconstruction.png`、`inspection.png`、`dataset.png`、`settings.png` 和 `models.png`。
- Windows 启停、模型下载、可选依赖和 GPU 推理实际运行。PowerShell、Linux Bash 与 Compose 通过静态检查。Linux、Docker 及外部远程检测服务未实机运行。

## 未通过项与限制

- LLM/VLM 配置读取、密钥保护、连接探测和在线验收命令已实现。因当前没有项目授权凭证，探测返回未配置，真实在线 Function Calling、多步空间规划与 VLM 视频语义未验收。成本阈值依据服务端回报的用量控制后续调用。
- 视频任务使用有限采样，每次追踪最多 240 帧。长视频按时间段多次执行。轨迹长度和速度使用像素单位。
- 质检验收到合成零件，工业生产精度需要使用用户现场参考样本另行校验。数据标注的审核和几何编辑以单样本为主。英文语言切换覆盖首页、导航和设置，部分专业查看器仍使用中文文案。
- 新增源码发布许可证仍待维护者确认。模型、运行数据和本地下载素材均保留在忽略目录。
