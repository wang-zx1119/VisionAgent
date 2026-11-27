# Step 1 验收记录

验收日期为 2026-11-26。Windows 本地应用、CPU/CUDA 推理和核心自动化测试通过。在线 LLM/VLM 验收仍缺少配置。

## 硬件与真实推理

实测 Windows 11，Intel Core i7-12700H（20 逻辑 CPU）、约 15.7 GiB 内存、NVIDIA GeForce RTX 3060 Laptop GPU（6144 MiB，驱动 610.60）。Python 3.12.16、Node.js 24.22.3、PyTorch 2.10.0、torchvision 0.25.0。GPU wheel 使用 CUDA 12.8，CUDA 可用。

基准使用 [样图](../examples/sample.jpg)，源图 960×480，SSDLite320 MobileNetV3 Large COCO_V1 模型输入 320×320，阈值 0.35。每台设备先完成一次前向，再测三次。计时包含张量传输与结果回传，首次权重加载另计。

| 模式 | 首次前向 | 三次预热后推理 | 峰值 CUDA 张量分配 | 输出 |
| --- | ---: | --- | ---: | --- |
| CUDA wheel，`cuda:0` | 770.79 ms | 46.53、53.25、41.71 ms | 51.50 MiB | person 1、cat 1 |
| 同一 CUDA wheel，`cpu` | 88.09 ms | 62.34、57.76、55.91 ms | — | person 1、cat 1 |
| 独立 CPU-only wheel，`cpu` | 59.08 ms | 48.19、59.22、46.87 ms | — | person 1、cat 1 |

显存数据使用 PyTorch `max_memory_allocated`，计量张量峰值。驱动上下文与保留内存另外占用显存。检测框与完整置信度见 [Windows 双设备基准](benchmark-windows.json) 和 [CPU-only 基准](benchmark-windows-cpu.json)。

## 自动化测试

| 检查 | 结果 |
| --- | --- |
| Python `python -m pytest -q` | 12 通过。含真实 CPU 检测、CUDA 不可用时的 CPU 回退、视频抽帧、文件与任务路径、SSE 重放、取消、错误与恢复。Starlette TestClient 有一条 httpx 迁移弃用提示 |
| OpenAI-compatible 协议 | HTTP 测试夹具通过分片 Function Calling、工具结果回传结构、SSE 文本、多模态请求格式、重试及 Token 费用检查 |
| 远程检测协议 | HTTP 测试夹具通过 JPEG multipart 与检测响应契约 |
| TypeScript 与 Vite | 类型检查和生产构建通过 |
| Edge / Playwright | 4 项通过，断言等待覆盖了 Windows 首次 CUDA 初始化和模型加载 |
| Windows 安装和启停 | `setup.ps1 -Profile cuda-low`、`start.ps1 -TestMode`、`stop.ps1` 实际执行通过，确认 8765 无监听 |
| Linux / Docker | Shell 脚本通过 Bash 语法解析，Compose YAML 和回环端口绑定检查通过。当前机器未执行 Linux 或容器运行 |

## 浏览器演示

浏览器使用明确标注的测试 Provider 驱动预设场景，由真实工具在 `cuda:0` 执行推理。以下结果来自末轮测试的 SQLite 事件：

| 演示 | 实测结果 |
| --- | --- |
| 全类别图像检测 | 显示 2 个框，person 1、cat 1。验证原图/检测图切换、结构化表格、报告与 JSON 下载 |
| 指定类别 | 参数为 `labels: ["person"]`，检测结果为 person 1 |
| 视频抽帧后检测 | Edge 预览 3 秒 H.264 视频。取 1 秒即第 20 帧，随后检出 person 1 |
| 历史、SSE 与异常 | 重载页面后从历史重放。无效 JPEG 返回可见错误，阈值超界记录工具失败及任务失败 |

## 待验收和限制

- 当前项目没有可用 LLM/VLM 配置。实际在线规划选工具、在线模型报告、VLM 图像理解和供应商账单仍待验收。提供的 HTTP 夹具验证客户端协议。
- 远程检测服务、Linux 实机和 Docker 容器未运行。两个 GPU profile 当前共用同一个轻量检测器配置。
- 检测结果限于模型支持的 COCO 类别和指定帧。后续的跟踪、深度、三维及 MCP 客户端接入见 [Step 2 指南](STEP2_INTEGRATION_GUIDE.md)。
- 项目发布许可证仍待维护者确认。权重由脚本从上游下载。再发行包含权重的镜像前需核对权重条款。
