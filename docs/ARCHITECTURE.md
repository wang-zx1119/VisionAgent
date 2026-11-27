# Studio 架构

VisionAgent Studio 使用一个本机 HTTP Origin，FastAPI 提供任务和媒体 API，Vite 构建的 React 工作区读取相同来源的数据。Python 注册现有 2D、视频、空间重建、工业检测与数据集工具。MCP stdio 入口复用视觉工具契约。

| 模块 | 职责 |
| --- | --- |
| `apps/web` | Porcelain 首页、Explorer、媒体与产物 Viewer、Workflow Editor、资源检查器及 SSE 回放 |
| `apps/api/main.py` | 会话隔离、受限上传、任务与节点管理、事件、资源读数 |
| `visionagent/plans.py` | 计划契约、有向无环图、绑定和条件 |
| `visionagent/graph_engine.py` | Function Calling 规划、三条资源 lane、修正、报告 |
| `visionagent/runtime.py` | 有界优先队列、任务生命周期与旧测试 Provider 兼容 |
| `visionagent/checkpoints.py`、`storage.py` | SQLite WAL、图版本、节点和事件事务、Artifact 索引与校验 |
| `visionagent/local_models.py`、`models.py` | 权重、模型生命周期、GPU 准入、回退、运行时读数 |
| `visionagent/verification.py` | 产物结构及视觉和几何的一致性检查 |

任务入口校验附件和计划后返回 202。执行器以单个协调器调度一个图，在图内并行推进已就绪分支。节点对输入解析后执行视觉工具。正向结果先核验，再提交检查点和 SSE。失败反馈可触发有限修正。前端通过 SSE 读取事件，并按需读取节点快照。重启后的图任务从已持久化边界恢复。

单用户服务默认绑定 loopback。媒体按会话隔离，下载返回准确类型或附件。多个 API 进程需要不同的数据目录。公网部署需要额外身份认证、配额、媒体隔离和应用安全审查。 [API](API.md) · [执行引擎](DYNAMIC_PLANNING_ENGINE.md) · [检查点](TASK_CHECKPOINTS.md)

## Step 4 运行路径

`providers.py` 负责官方 DeepSeek 的非思考/思考参数、工具参数流和用量。隔离评估用 `api_ledger.py` 按任务与实验组预留费用，收到供应商 usage 后结算。`profiling.py` 在模型适配、图节点、验证器与文件存储边界收集时间。Benchmark Viewer 由 FastAPI 读取固定的本地结果索引，支持下载索引中列出的 JSON。 [系统架构图](assets/architecture/system.svg) · [DeepSeek 集成](DEEPSEEK_INTEGRATION.md)
