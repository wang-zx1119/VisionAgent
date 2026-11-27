# 第三方来源与许可证

## Step 3

- `@xyflow/react` 12.10.1 与 `react-markdown` 10.1.0 使用 MIT。通过原版 npm 包集成。 [React Flow](https://github.com/xyflow/xyflow) · [react-markdown](https://github.com/remarkjs/react-markdown)
- Newsreader 和 Noto Serif SC 使用 SIL Open Font License 1.1。本地分发 Fontsource 5.2.10 和 5.2.8 的原版 WOFF2。版权与许可文本位于 [Newsreader OFL](apps/web/public/licenses/newsreader-OFL.txt) 和 [Noto Serif SC OFL](apps/web/public/licenses/noto-serif-sc-OFL.txt)。
- ONNX 1.20.1 用于结构检查与导出，遵循 Apache-2.0。ONNX Runtime 1.24.4 采用 MIT。导出的图在本地保存，实际权重与模型授权继续适用。 [ONNX](https://github.com/onnx/onnx) · [ONNX Runtime](https://github.com/microsoft/onnxruntime)

## Step 2

- Transformers、Grounding DINO Tiny、SAM 2.1 Hiera Tiny、Depth Anything V2 **Small** 和 RT-DETRv2 R18 权重页标注 Apache-2.0。具体权重 SHA-256 及模型仓库版本在 `visionagent/catalog.py`。 [DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) · [SAM](https://huggingface.co/facebook/sam2.1-hiera-tiny) · [Depth Anything](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) · [RT-DETR](https://huggingface.co/PekingU/rtdetr_v2_r18vd)
- MoGe v2 官方源码及 ViT-B Normal 权重页面标注 MIT。torchvision 分类和姿态权重来自 PyTorch 官方下载站，分别核对 ImageNet 与 COCO 数据条款。 [MoGe](https://github.com/microsoft/MoGe) · [MoGe 权重](https://huggingface.co/Ruicheng/moge-2-vitb-normal) · [torchvision 模型](https://docs.pytorch.org/vision/stable/models.html)
- Supervision、Open3D、ONNX Runtime、Three.js 和 MCP Python SDK 使用 MIT，COLMAP 使用 BSD-3-Clause。RapidOCR 使用 Apache-2.0。FFmpeg 编解码器二进制由可选发行包或系统提供，分发该二进制需核对其实际编译选项与许可证。 [上游版本与模块](docs/UPSTREAM_RESEARCH.md)
- Gerrard Hall、Supervision 原始视频及本地衍生媒体用于验收，未随仓库提交。示例许可与来源、下载及转码流程记录在 [示例指南](docs/DEMO_GUIDE.md)。

## 基础依赖与媒体

| 组件 | 来源及许可证 | 使用方式 |
| --- | --- | --- |
| PyTorch 2.10.0 | [源码与许可证](https://github.com/pytorch/pytorch/tree/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0) · BSD-3-Clause | 官方 CPU/CUDA wheel，用于运行张量计算和模型权重 |
| torchvision 0.25.0 | [源码与许可证](https://github.com/pytorch/vision/tree/8ac84ee75afb1c327902156b5336f56ad63b7e2f) · BSD-3-Clause | 官方 wheel，调用 SSDLite 检测实现 |
| OpenCV headless 4.13.0.92 | [打包项目](https://github.com/opencv/opencv-python) · MIT；[原生代码](https://github.com/opencv/opencv/tree/b4c5ec4042) · Apache-2.0 | 使用原版 wheel 及其内置编解码器。具体组件许可见发行包的 `LICENSE.txt` 与 `LICENSE-3RD-PARTY.txt` |
| Pillow 13.0.0 | [许可证](https://github.com/python-pillow/Pillow/blob/12.1.1/LICENSE) · MIT-CMU（wheel 元数据） | 原版 Python wheel |
| React/React DOM、Vite、Lucide | [React](https://github.com/facebook/react) · MIT；[Vite](https://github.com/vitejs/vite) · MIT；[Lucide](https://github.com/lucide-icons/lucide) · ISC（含原 Feather 归属） | npm 原版包，版本在前端锁文件中 |
| FastAPI、Uvicorn、Pydantic、httpx | [FastAPI](https://github.com/fastapi/fastapi) · MIT；[Uvicorn](https://github.com/Kludex/uvicorn) · BSD-3-Clause；[Pydantic](https://github.com/pydantic/pydantic) · MIT；[httpx](https://github.com/encode/httpx) · BSD-3-Clause | 原版 Python 依赖，其他依赖见锁文件和发行包元数据 |
| CLIP/FAISS 旧项目 | [abinthomasonline/clip-faiss](https://github.com/abinthomasonline/clip-faiss) · MIT · 本地历史 `8749162` | 旧实现归档于 `archive/clip-faiss`。保留 [原许可证](third_party/clip-faiss.LICENSE) |

### 权重与训练数据

官方 [SSDLite COCO_V1 模型定义](https://github.com/pytorch/vision/blob/8ac84ee75afb1c327902156b5336f56ad63b7e2f/torchvision/models/detection/ssdlite.py) 指向 [官方权重](https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth) 和 COCO 训练配方。上游源码为 BSD-3-Clause。该固定模型定义未提供单独的权重授权声明。安装脚本从上游下载原文件并校验 SHA-256，仓库与发布源码不包含权重。再发布权重或镜像前应单独核对权重和训练数据条款。 [COCO 数据集使用条款](https://cocodataset.org/#termsofuse)

### 演示媒体

示例使用 NASA 公共领域照片及 CC0 猫照片，制作了拼图和无声缩放短片。来源、衍生处理及复现方式见 [示例说明](examples/README.md)。用于生成示例的 FFmpeg 开发工具未随代码分发。

VisionAgent 自主开发源码采用 Apache-2.0。第三方组件和资产保留各自的条款及版权归属。见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。

## Step 4 评估与展示

COCO 及 LVIS 图片依图片原始声明处理。Middlebury 数据、MOTChallenge 标注与样片及 MVTec AD 仅在本地评估中使用。MVTec AD 的限制适用于原始数据与受限衍生媒体。源码库只保留被选中的公开 ID、统计与校验摘要。评估命令可选用 LVIS API 与 TrackEval。README 截图包含授权范围内的仓库公共样例和 CC0 室内图。Porcelain Logo 与架构图独立绘制，字体版权保留在仓库相应字体资产。 [授权说明](docs/LICENSE_REVIEW.md) · [媒体来源](docs/DEMO_GUIDE.md)
