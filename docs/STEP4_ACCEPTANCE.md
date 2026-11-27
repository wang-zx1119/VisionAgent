# VisionAgent Step 4 验收

本地版本 0.4.0，分支 `visionagent-step4`，起点 `ec01ad1`。平台为 Windows 11、i7-12700H、RTX 3060 Laptop 6 GiB、Python 3.12.16、PyTorch 2.10.0 + CUDA 12.8。真实在线测试、公开数据集和压力测试使用隔离数据目录。正式配置由已有的 Windows DPAPI 机制读取。

| 验收项 | 状态与证据 |
| --- | --- |
| DeepSeek 文本、工具调用和思考模式 | **已实测**。实际文本流、工具参数拼接、本地执行和结果回传通过。思考模式完成两轮工具协议，内部推理只用于协议回放。 |
| VLM、动态 DAG、网页 | **已实测**。公开图片测试通过。未预设的三物体空间请求生成七节点 DAG，交付场景及三份实例几何。真实浏览器执行抓取了掩码、执行图和用量。 |
| 在线成功率和评分 | **部分达到预期**。预选 8 项首次 7 项通过。视频因预算预检失败，调整该隔离任务上限后补测通过。四项试跑执行了语义核验。评分检查图结构、工具家族、可下载产物和可核查事实，保留首次失败。 |
| 后续能力与重规划 | **已实测**。后续问题复用深度产物，未执行新深度节点。人工注入的无效裁剪由真实在线计划修复。固定视频错误的三种回放保留了两次失败。 |
| 用量和费用 | **已实测用量**。55 次调用，139,712 tokens，高峰费率合计估算 ¥0.29823728，剩余授权预算 ¥29.70176272。未读取账单，价格和重试口径见费用报告。 |
| 七条本地工作流 | **已实测 7/7**。开放检测与掩码、交通追踪、室内几何、近处实例、Gerrard Hall SfM、工业质检及数据集导出。Gerrard Hall 注册 5/5 张，1,760 点，平均重投影误差 0.237 px。四种 COCO/YOLO 归档均解包检查。见[七条流程结果](../benchmarks/results/demos.json)。 |
| Benchmark 框架与对照 | **已实测子集**。60 条固定用例定义，在线只运行预选 8 条及独立补充和对照实验。固定、Schema 和完整 Agent 的共享三项均通过，VLM 事实检查 1/2。固定流程运行器查看了全部 60 项，初测适用 42 项，32 项通过，18 项无固定流程或缺少 OCR 样例。保留失败、输入绑定复测、JSON、CSV 和图表。完整的 60 项在线矩阵尚未测。 |
| Scheduler 与模型缓存 | **已实测**。No Cache、LRU、Resource-aware 各 50 项。Resource-aware P50/P95 为 747/2,091 ms，LRU 为 729/3,015 ms。资源策略吞吐高 8.5%，LRU 中位更低。保留 Step 3 各 15 次的历史读数，两个工作负载不同。 |
| Quality profiles 与标注数据 | **已实测子集**。COCO 检测 100 图、掩码 24 图。DINO 的 Fast/Balanced/Precise 同类 AP 为 .378/.409/.501。MVTec bottle 32 图，图像 AUROC .990，缺陷 IoU .427。LVIS 64 图 AP .662，MOT17 120 帧 HOTA .388、IDF1 .450。用 Middlebury 三个标注场景替代 NYU，复测 Depth Anything 和 MoGe-2。第二个 SfM 场景 South Building 注册 5/5 张。 |
| ONNX Runtime | **已实测**。FP32 MobileNetV3 CPU 与 CUDA，ORT P50 2.635/3.195 ms，各 30 次，CUDA trace 122 个内核。设备绑定 P50 2.957 ms。生产 CUDA 仍用 PyTorch。 |
| 并发、恢复、故障 | **已实测与注入**。50 项三并发短压测和约六分钟的 100 项驻留压测均无失败，SQLite 完整性为 `ok`。未测数小时持续负载。真实 API 进程中断后只重跑两节点，复用了已完成节点。网络、认证、限速、余额等异常通过受控测试。 |
| 回归与打包 | **已实测**。38 项 Python 回归、生产 TypeScript/Vite 构建、Windows CPU 和 CUDA 两套干净安装通过。离线 Edge 14 项通过，其中 1 项发生浏览器上下文关闭后重试通过。另有独立的真实在线 Edge 通过。 |
| Linux、Docker、GitHub CI | **实现待环境验证**。提供 Linux 脚本、基础镜像、Compose 与 CI 配置。宿主机没有 Docker 引擎和可用 WSL 发行版，也未触发远程 CI。 |
| 产品复核 | **已实测**。新增只读 Benchmark Viewer，测试筛选与原始报告下载。沿用 Porcelain 双主题、交互式 Viewer、资源与模型检查、设置和 DAG。保留 1440、1920、2560 及窄屏截图。 |
| 安全与第三方授权 | **本地核查完成**。分开核对 Git 历史、npm 和 Python 核心锁。模型权重、私有配置和受限媒体留在本地。推荐 Apache-2.0，采用须维护者确认。 |
| README 与技术文档 | **已交付**。双语 README、真实媒体、设计说明、架构及基准图、社交封面、部署与扩展指南。技术手册包含面试讨论与可采用的简历表述。 |
| 本地 RC 标签与公开发布 | **受发布门槛阻塞**。源码许可证待确认，Linux/Docker 实机待验证。没有创建 `v1.0.0-rc.1` 标签，也未推送或对外发布。 |

[基准结果](BENCHMARK_RESULTS.md) · [消融实验](ABLATION_STUDY.md) · [压力与恢复](STRESS_TEST_REPORT.md) · [费用](API_COST_REPORT.md) · [安全](SECURITY_REVIEW.md) · [已知限制](KNOWN_LIMITATIONS.md)

正式站点已更新至 0.4.0，首页 HTTP 200，健康状态为 `ok`，原有 LLM/VLM 和云图片设置可用。

## 交付位置

| 位置 | 内容 |
| --- | --- |
| `apps/web`、`apps/api` | Studio 前端、服务、设置、事件和基准接口 |
| `visionagent` | 工具与模型适配、调度、协议、图执行、复用与恢复 |
| `benchmarks/cases`、`benchmarks/results` | 用例、经过检查的原始结果和 Viewer 索引 |
| `scripts`、`tests`、`.github/workflows` | 启动部署、诊断、测试和 CI 配置 |
| `docs/assets`、`var/step4-screens` | 可随仓库分发的压缩媒体与本机原始截图 |
| `var/step4` | 本机 CSV、实验账本、原始下载与隔离环境 |

[英文 README](../README.md) · [中文 README](../README.zh-CN.md) · [文档和扩展](DEVELOPER_GUIDE.md) · [求职技术指南与简历候选](PROJECT_TECHNICAL_GUIDE.md) · [发布检查清单](RELEASE_CHECKLIST.md)
