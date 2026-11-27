# API

交互式 API 文档由本地服务在 `/docs` 提供。应用使用一个本机 HTTP Origin，默认端口 8765。

| 方法与路径 | 功能 |
| --- | --- |
| GET `/api/health`、`/api/system` | 健康、模型配置和硬件 |
| GET `/api/tools`、`/api/models` | 工具契约与模型 |
| GET `/api/resources` | 设备、模型驻留、队列容量和调度事件 |
| POST `/api/models/unload` | 释放本地检测器 |
| GET / POST `/api/sessions` | 会话列表和创建 |
| PATCH `/api/sessions/{session}` | 重命名，以 JSON `{"title":"分析"}` 提交 |
| POST `/api/sessions/{session}/media?filename=sample.jpg` | 请求体为文件原始字节，返回媒体 ID。默认上限 64 MB |
| GET `/api/sessions/{session}/artifacts/{artifact}` | 会话范围产物读取，`?download=true` 强制下载 |
| POST `/api/sessions/{session}/tasks` | JSON `{"prompt":"…","input_ids":["…"]}`，返回 202 与任务 ID |
| GET `/api/sessions/{session}/tasks` | 会话任务历史 |
| GET `/api/sessions/{session}/tasks/{task}` | 当前任务状态、回答及错误 |
| GET `/api/sessions/{session}/tasks/{task}/graph` | 计划版本、节点状态、输入输出和历史 |
| POST `/api/sessions/{session}/tasks/{task}/pause` | 请求在节点边界暂停 |
| POST `/api/sessions/{session}/tasks/{task}/resume` | 恢复暂停任务 |
| POST `/api/sessions/{session}/tasks/{task}/nodes/{node}/retry` | 失效并重跑指定节点与下游 |
| POST `/api/sessions/{session}/tasks/{task}/nodes/{node}/cancel` | 取消当前图中尚未完成的节点 |
| POST `/api/sessions/{session}/tasks/{task}/cancel` | 标记任务已取消 |
| GET `/api/sessions/{session}/tasks/{task}/events` | SSE，可从 Last-Event-ID 或 after 继续 |

SSE 中 `data` 为含 `id`、`type`、`payload`、`created_at` 的 JSON 对象。主要事件为 `status`、`planning`、`tool_started`、`tool_result`、`tool_error`、`text`、`usage` 和 `report`。达到终态并送出所有历史后发送 `done` 事件。

上传校验 JPEG、PNG、WebP、MP4、WebM、MOV、AVI 内容与媒体尺寸。本机解码器支持的浏览器预览编解码器可能不同。提供的 H.264 示例已验证 Edge 可预览。
