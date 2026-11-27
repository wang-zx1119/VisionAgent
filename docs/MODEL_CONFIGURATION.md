# 模型与硬件配置

Settings 支持单独编辑 LLM/VLM、测试流式 Function Calling 和图像输入、配置成本阈值及控制云端图像。保存后本地设置覆盖启动时的 `.env` 默认值。Windows 在 `DATA_DIR/studio-settings.json` 使用当前用户 DPAPI 保护密钥，其他平台使用 0600 文件。读取接口只返回密钥是否存在。Agent Mode 对调用次数、估算输入和最大输出 Token 预留预算，配置费率后还预留估算成本。实际 Token 以供应商返回的 usage 为准。

Model Manager 显示可选权重、路径、下载状态、设备、延迟和错误。可配置 `VISION_FP16` 与 `MODEL_UNLOAD_AFTER_TASK`。参考 [模型兼容性](MODEL_COMPATIBILITY.md)。

调度策略为 `VISION_SCHEDULER=no-cache|lru|resource-aware`。用 `VISION_GPU_BUDGET_MIB` 配置预算，或在设置中保存。开启 `VISION_ONNX_CPU` 后，存在匹配 ONNX 图的 CPU 分类或深度任务使用 ORT。

Agent Mode 实测前，在 Settings 保存有授权的 LLM 与 VLM 端点并执行两项探测。启用云端图像分享后，VLM 才可接收用户选定的图片或采样帧。完整验收用 `python -m scripts.verify_online --run-agent`。仅验证规划器可追加 `--llm-only`。当前本机缺少经授权的在线模型配置。

从项目根目录读取 `.env`，已设置的环境变量优先。修改配置后重启 API。

| 设置 | 用途 |
| --- | --- |
| `LLM_BASE_URL`、`LLM_MODEL`、`LLM_API_KEY` | 在线规划。Base URL 应含供应商所需版本前缀，例如 `https://api.openai.com/v1`，适配器追加 `/chat/completions` |
| `VLM_BASE_URL`、`VLM_MODEL`、`VLM_API_KEY` | 可选图像语义模型。配置后注册 `describe_scene`，调用时发送最大边 1024 像素的 JPEG |
| `LLM_INPUT_USD_PER_MILLION` 等四项费率 | 分别配置 LLM/VLM 输入与输出每百万 Token 的 USD 费率。成本按响应返回的 Token 数估算 |
| `PROVIDER_TIMEOUT`、`PROVIDER_RETRIES` | 流式请求时间预算与预输出重试上限。默认 60 秒和 2 次 |
| `PROVIDER_MODE` | 默认 `live`。显式设为 `test` 运行标注的验收场景 |
| `DETECTOR_WEIGHTS` | 默认下载路径为 `var/models/`。自定义路径应指向同结构的可信权重 |
| `DEVICE` | `auto`、`cpu`、`cuda-low`、`cuda` 或 `remote` |

规划服务须支持流式 Chat Completions 和流式 `tools`，VLM 须支持多模态 `image_url`。自托管的兼容服务可使用空 Key。规划模型收到提示、附件名称、历史摘要及工具结果。图像语义工具会把选定图像发送给配置的 VLM，远程检测模式会发送选定图像给配置的检测服务。

`auto` 在 CUDA 可用时选 GPU。 `cuda` 与 `cuda-low` 在 Step 1 使用相同的 SSDLite 320×320、单图单工配置，保留两项部署配置供后续调度扩展。CUDA 不可用或在模块加载及推理阶段发生可识别的 PyTorch 运行错误时回退到 CPU。实际设备记入检测结果。模型首次调用加载，可用 `POST /api/models/unload` 释放，运行中可能返回 409。

默认模型为 torchvision SSDLite320 MobileNet V3 Large 的 COCO_V1 权重，约 13 MB。类别使用英文 COCO 名称，框坐标以 EXIF 方向校正后的源图像像素为准。命令 `python -m scripts.download_model` 校验完整 SHA-256。 `python -m scripts.diagnose` 显示配置状态及硬件， `python -m benchmarks.detector --require-cuda` 运行真实双设备基准。

远程模式为可选 HTTP 适配。设置 `REMOTE_MODEL_URL` 为完整服务 URL，按需设置 `REMOTE_MODEL_KEY`。服务接收 multipart 字段 `image`（JPEG）与 `options`（包含 labels、threshold 和 max_detections 的 JSON 字符串），返回符合 `visionagent.contracts.Detections` 的 JSON。响应尺寸必须等于输入图像，检测框须在源坐标范围内。远程服务接入由部署方提供。

## DeepSeek 与实验预算

在 Studio Settings 保存 `https://api.deepseek.com` 和模型 `deepseek-flash`，测试 LLM 与 VLM 各自的能力。官方协议支持按端点选择 Thinking。云图片必须通过已授权的媒体设置。现有按任务的美元预算和价格使用 USD。隔离的 Step 4 Ledger 使用人民币高峰费率和独立累计预算。 [设置及验证](DEEPSEEK_INTEGRATION.md) · [计量报告](API_COST_REPORT.md)
