# 模型兼容性

Step 3 延用表中 PyTorch 与本地 CPU 路径，并增加两个 CPU ONNX 导出模型。MobileNetV3 分类使用固定 224×224，Depth Anything V2 根据实际输入形状选择已导出会话。两者使用同样的源码权重和预处理。检测、SIFT 和工业 patch bank 保持已有部署依赖。 [ONNX 支持边界](INFERENCE_OPTIMIZATION.md) · [本机结果](STEP3_BENCHMARK.md)

| 模型或库 | 作用 | 来源 |
| --- | --- | --- |
| torchvision SSDLite | COCO 检测、CPU 备用 | 一阶段锁定版本与权重 |
| RT-DETRv2 R18 | 额外通用检测、类别筛选 | PekingU Hugging Face Safetensors |
| Grounding DINO Tiny | 开放词汇检测 | IDEA-Research Hugging Face Safetensors |
| SAM 2.1 Hiera Tiny | 框与点提示实例分割 | Meta Hugging Face Safetensors |
| Depth Anything V2 Small | 对齐的相对逆深度 | Depth Anything Hugging Face Safetensors |
| MoGe-2 ViT-B Normal | 单视角几何与相机估计 | Microsoft v2 推理代码、作者公开权重 |
| MobileNetV3 Small | ImageNet 分类和工业特征编码 | torchvision 官方 checkpoint |
| Keypoint R-CNN | 图片中的 COCO 人体关节点 | torchvision 官方 checkpoint |
| RapidOCR 1.4.4 | PP-OCR 中英文文字区域和识别 | ONNX Runtime CPU |
| Supervision 0.26.1 | ByteTrack | 上游发行包 |
| Open3D 0.19.0 / PyCOLMAP 3.13.0 | 点云与 CPU 稀疏重建 | 上游发行包 |

Transformers 4.57.6 对 DINO、SAM 和深度模型提供原生 Torch 调用，Windows 无需额外编译 CUDA 算子。RT-DETRv2 作为官方许可明确的额外通用检测器，在线编排工具与本地示例复用同一个接口。使用 OpenCV headless 4.13.0.92，Supervision 与 RapidOCR 通过显式依赖清单安装，避免两个不同 OpenCV wheel 共用 cv2 命名空间。

本地可在 CPU、auto、cuda-low、cuda 间选择。默认 FP32，可用 `VISION_FP16=true` 为 SAM、Depth Anything 和 MoGe 启用 CUDA 混合精度。模型切换时先卸载之前的模型，`MODEL_UNLOAD_AFTER_TASK=true` 可额外在每次任务释放。CUDA OOM 可切 CPU。显存记录分别报告 PyTorch 张量分配峰值和缓存保留峰值。跨进程或整卡显存峰值需额外采样。远程适配仍支持 Step 1 的通用检测协议。

## Step 4 推理核对

MobileNetV3 的 ORT CUDA 在独立目录使用主环境提供的 CUDA 和 cuDNN DLL。分析记录确认内核由 CUDA EP 执行，模型前向和传输时延按相同张量测量。CPU ONNX 仍可显式启用，日常 CUDA 继续使用 Torch。Fast / Balanced / Precise 的精度差异以 COCO 和 Middlebury 标注子集报告。 [结果](BENCHMARK_RESULTS.md)
