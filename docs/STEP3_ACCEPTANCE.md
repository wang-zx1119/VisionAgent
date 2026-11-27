# VisionAgent Step 3 验收

测试环境为 Windows 11、Core i7-12700H、RTX 3060 Laptop 6 GiB 和 Edge。版本为 VisionAgent Studio 0.3.0。使用独立数据目录运行验收。正式站点仍使用现有会话数据库。

| 项目 | 本机结果 |
| --- | --- |
| Python | 30 通过。覆盖现有 API、MCP 与视觉工具，并增加 DAG、作用域、缓存、优先级、并行节点、修正和恢复测试 |
| Web | TypeScript 与 Vite 生产构建完成。Edge Playwright 13 通过 |
| 工作流 | 六类 Step 2 演示加最近三物体，共七条真实工作流通过。节点产物使用 Vision 级检查 |
| 检查点 | 在真实深度模型节点执行中终止 API 进程。重启发现暂停任务，恢复时复用已提交的缩放节点，并完成后续两节点 |
| OOM 恢复 | 受控测试验证 GPU、Fast GPU、CPU 三步路径。实测视觉任务未出现 CUDA OOM |
| ONNX | MobileNetV3 分类和 Depth Anything V2 Small 已导出并在 CPU 应用路径对比。输出一致性与延迟见基准 |
| 在线连接 | 本机无经授权的真实 LLM 和 VLM 配置。结构化协议与本地多节点执行通过测试，真实云侧规划及语义核验待联调 |
| 界面 | Porcelain Light / Dark、系统主题、中文衬线、真实工作流图、资源读数、模型及组件界面通过两轮视觉检查 |

## 六类演示与复合任务

| 示例 | 真实产物 |
| --- | --- |
| 图像检测与分割 | 人、猫各一个检测框及独立掩码 |
| 视频追踪 | 一条轨迹、一次跨线、可播放跟踪 MP4 和时间统计 |
| 室内空间 | 四个家具实例、相对逆深度、120827 点的场景 PLY |
| 多视角 | 5 张视图全部成功注册，1760 个稀疏点，平均重投影误差约 0.237 px |
| 工业异常 | 正常参考银行、两张检验图及热力图，其中一件被标记异常 |
| 数据集 | 四条标注，COCO 和 YOLO 的检测与分割四种归档验证通过 |
| 最近三个物体 | 桌子、沙发、椅子独立 PLY，保留场景 PLY 和三对相对空间关系 |

[工作流数据](step3-evidence/demos.json) · [重启数据](step3-evidence/restart.json) · [性能基准](STEP3_BENCHMARK.md) · [视觉审查](UI_VISUAL_REVIEW.md)

## 使用与边界

Windows 从根目录执行 `.\scripts\start.ps1`，打开 [VisionAgent Studio](http://127.0.0.1:8765/)。本地工作流可直接操作。在线设置步骤与验收命令见 [模型配置](MODEL_CONFIGURATION.md)。临时服务在测试后关闭。

当前任务协调器为单进程，工具并发发生在图内，原生调用只能在检查边界暂停或停止。ONNX 当前验收固定尺寸 CPU 路径。CUDA EP、动态尺寸、I/O Binding 和 Linux 实机兼容留待验证。Vite 对懒加载的点云 chunk 提示包体超过 500 kB。

颜色、字体、组件和截图索引见 [Porcelain 设计](UI_DESIGN_SYSTEM.md)。第三方依赖及授权见 [第三方清单](../THIRD_PARTY_NOTICES.md)。后续建议见 [Step 4 接入](STEP4_INTEGRATION_GUIDE.md)。
