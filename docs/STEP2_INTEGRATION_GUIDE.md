# Step 2 接入指南

- 使用 `visionagent.tools.Tool` 注册图像分割、相对深度或点云工具。定义参数 Pydantic 模型、输入模态、结果类型、资源配置及超时。注册后立即进入 REST 工具目录及在线规划模型的工具定义。
- 复用 `Context.get` 与 `Context.save`。掩码、深度图、点云文件仍使用当前会话及任务的产物 ID，请求与响应使用像素坐标、时间戳与约定单位。
- 在 `visionagent.models` 引入 Grounding DINO、SAM 2 和 Depth Anything 等独立适配器。分别验证 Windows CPU、CUDA 和权重许可。先测单次显存和端到端延迟，再决定低显存的分阶段加载策略。
- 在工具注册层接入 MCP 客户端。将发现的输入 Schema 显式映射为本地允许的工具，统一错误、白名单和产物访问。VideoXAgent 的 MCP 服务结构可作对照。
- 在工作台结果组件注册掩码、深度热图与点云渲染器。Three.js 优先按需加载，中文 UI 保留可下载的原始结果及坐标约定。
- Reconstruct、轨迹跟踪或批量任务需要独立的容量与恢复设计。先保持现有单工入口和事件契约，再按任务规模引入显存感知调度、异步任务代理或 PostgreSQL。
