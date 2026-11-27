# VisionAgent 工具目录

`GET /api/tools` 返回当前工具的完整输入和输出 JSON Schema、模型能力、超时和 Artifact 类型。所有像素框使用左上原点的 XYXY，检测框附带归一化坐标。输入 Artifact 必须来自当前会话，并在任务附件里明确引用，或由当前任务的工具前序生成。数据库记录运行模式和完整执行事件。

| 用途 | 工具 |
| --- | --- |
| 基础处理 | media_metadata、transform_image、compare_images、extract_frame |
| 检测 | detect_objects、detect_rt_detr、detect_open_vocab |
| 分割、分类、姿态、OCR | segment_instances、classify_image、detect_pose、read_text |
| 视频处理 | sample_video、clip_video、track_video、video_count_windows |
| 空间几何 | estimate_depth、sample_depth、make_point_cloud、reconstruct_scene、estimate_camera_geometry、inspect_point_cloud |
| 质量检测 | train_inspection、inspect_samples |
| 数据集 | create_dataset、auto_label_dataset、export_dataset |
| 可选在线语义 | describe_scene、summarize_video |

显式工具模式使用原有任务创建入口，增加 `tool` 和 `parameters`。选择 `demo` 则执行内置工作流并使用相同的校验、任务状态和 SSE。无显式工具时交由在线模型，或者显式选用测试 Provider。设置里的云端媒体选项控制图像和视频采样帧发送。

`python -m visionagent.mcp_server` 启动 stdio MCP。SDK 客户端可发现 `list_visual_tools` 和 `run_visual_tool`，后者使用同一工具注册与任务执行校验。默认数据目录 `var/mcp`，可在独立服务环境用 `MCP_DATA_DIR` 指定已导入 Artifact 的目录。任务执行期间维持单工。
