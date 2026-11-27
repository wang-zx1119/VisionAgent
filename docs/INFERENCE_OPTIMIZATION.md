# 推理优化

本阶段导出了 MobileNetV3 Small 分类和 Depth Anything V2 Small 两种实际权重的 ONNX 图。ONNX 检查器完成完整结构验证，使用 ONNX Runtime 1.24.4 CPU Execution Provider 和完整图优化。两边使用同一份 FP32 输入张量、同一 PyTorch 图和相同后处理。

```powershell
uv pip install --python .venv/Scripts/python.exe "onnx==1.20.1" "onnxruntime==1.24.4"
.venv/Scripts/python.exe -m scripts.export_onnx mobilenet depth-anything --repetitions 8
```

设置 `VISION_ONNX_CPU=true` 并以 CPU 设备运行，就会对导出尺寸使用 ORT。分类模型为 224×224。深度模型的输入尺寸依预处理和画面长宽比变化，默认样例的 Balanced 输入为 518×770。尺寸不同或文件未导出时继续使用 PyTorch。用 `--image` 和 `--profile` 可以导出额外形状。工业补丁特征走现有 Torch 特征路径。

已比对 MobileNetV3 的前五类别顺序和 Depth Anything 对齐到原图的深度数组。当前 Windows 环境只有 ORT CPU/Azure EP，CUDA EP、I/O Binding、动态尺寸和 ONNX FP16 未获本机验收。导出脚本允许选择安装环境提供的 EP。固定尺寸避免模型内的形状转整数操作造成无声误差。参见 [ORT Execution Providers](https://onnxruntime.ai/docs/execution-providers/) 和 [实测结果](STEP3_BENCHMARK.md)。

模型驻留复用加载。SAM 缓存最近一张图的视觉编码，同一会话、像素、设备和精度的提示可复用。模型淘汰会同步从缓存释放其特征。ByteTrack 延续有界逐帧解码和 FFmpeg 流式写入。工业特征使用批量推理。数据集推理进度按样本记录，避免同时保留整批全分辨率中间张量。
