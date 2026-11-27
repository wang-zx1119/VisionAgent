# Step 3 性能实测

Windows 11 build 26300，Intel Core i7-12700H，RTX 3060 Laptop GPU 6 GiB，驱动 610.60。Python 3.12.16，PyTorch 2.10.0+cu128，Torchvision 0.25.0，Transformers 4.57.6，ONNX Runtime 1.24.4。本机桌面及其他程序可能影响显存可用量和耗时。权重和媒体来源见 [模型来源](UPSTREAM_RESEARCH.md) 和 [示例指南](DEMO_GUIDE.md)。

## RTX 3060 调度对照

以 3000 MiB 为感知策略预算。相同室内图和工业参考件交替执行。每组每种任务预热一次，随后测量三次。每次创建新会话并提交相同媒体内容，避免 Artifact 结果复用干扰模型缓存观察。耗时从提交任务到 SSE 结束，包含预后处理、产物写入、校验和事件。Allocator 峰值包含同进程已驻留模型。P95 为三次测量的描述统计。

| Balanced 策略 | 房间 P50 / P95 ms | 质检 P50 / P95 ms | 模型命中 / 未命中 / 淘汰 | 峰值 MiB |
| --- | ---: | ---: | ---: | ---: |
| No cache | 3843 / 6304 | 939 / 943 | 0 / 15 / 15 | 1515 |
| LRU | 3828 / 3919 | 726 / 736 | 3 / 12 / 12 | 1667 |
| Resource-aware | 4263 / 6323 | 964 / 982 | 3 / 12 / 12 | 1666 |

三组均完成全部任务且未触发真实 OOM。三槽缓存下，室内任务与工业模型交替导致多次驻留淘汰。此负载下资源感知策略未获得端到端速度收益。受控注入单独覆盖 CUDA OOM 后的降分辨率和 CPU 回退。

## 同一房间的推理档位

该对照只运行室内工作流。每档一次预热和三次采样，使用同一资源感知策略。

| 档位 | 任务 P50 / P95 ms | 进程峰值 MiB | 深度推理 P50 ms | 场景点数 |
| --- | ---: | ---: | ---: | ---: |
| Fast | 3760 / 4838 | 1404 | 44.12 | 120545 |
| Balanced | 2736 / 3728 | 1752 | 83.97 | 120827 |
| Precise | 3376 / 3413 | 1957 | 152.48 | 120897 |

三个档位均检测到四类家具，相对深度排序为桌子、沙发、椅子、灯。Fast 减少深度前向时间和显存，在这三次样本中整图耗时并未减少。点数受分辨率与体素规则影响。此处没有带深度真值的质量集，Precise 的精度优势仍需单独验证。

## ONNX Runtime CPU

同一房间图，同一组 FP32、预处理和后处理。两次预热后各执行八次。计时为模型前向加 CPU 张量输出，加载单列。只安装了 CPU 与 Azure EP。

| 模型 | PyTorch CPU P50 / P95 ms | ORT CPU P50 / P95 ms | PyTorch / ORT 加载 ms | 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| MobileNetV3 Small | 7.318 / 9.613 | 2.345 / 2.556 | 1919.5 / 85.4 | 0.0000410 |
| Depth Anything V2 Small | 1223.017 / 1357.979 | 1125.626 / 1214.377 | 2956.6 / 554.2 | 0.000230 |

CPU Runtime 路径再次经过真实 API 验证。MobileNet 前五类别一致，深度场平均绝对误差为 7.46×10⁻⁷。GPU SAM 同一素材用两个不同提示框运行。首个调用编码并解码使用 236.83 ms，第二个命中图像编码缓存使用 18.83 ms。该结果只有两次推理，且提示框不同。

## 复现和原始证据

- 调度与质量档位使用 `python -m scripts.benchmark_step3 --repeats 3`。 [调度原始数据](step3-evidence/scheduler.json)
- 导出和前向对照使用 `python -m scripts.export_onnx mobilenet depth-anything`。 [ONNX 原始数据](step3-evidence/onnx.json)
- 应用集成及 SAM 缓存使用 `python -m scripts.verify_step3_runtime`。 [应用路径证据](step3-evidence/runtime-parity.json)
- 验证抽帧冲突后的重规划、条件节点和异常产物使用 `python -m pytest tests/test_step3.py -q`。 [检查点实测](step3-evidence/restart.json)
