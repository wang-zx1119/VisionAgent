# 六类本地示例

打开 Studio 首页的「示例项目」，选择一个已准备素材的工作流。示例采用显式编排，运行实际检测、分割、解码、几何或质检工具。使用任意自然语言改变流程需要配置在线规划模型。在工作区也可以选择具体工具、输入 JSON 参数并引用跨轮次文件。

| 示例 | 输入与产物 |
| --- | --- |
| 开放词汇与分割 | 仓库的人与猫拼图，DINO 检测与 SAM 掩码，框、计数、RLE 与叠加图 |
| 交通 | 真实车辆视频片段，SSDLite + ByteTrack，方向、区域、轨迹、标注 MP4 与时间序列 |
| 室内 | 真实室内照片，家具检测、实例分割、相对逆深度和 Open3D 场景与实例 PLY |
| 重建 | Gerrard Hall 的同场景实拍图，PyCOLMAP 相机位姿、重投影误差与稀疏 PLY |
| 质检 | 程序生成的五张零件图，3 张拟合正常库，2 张留作测试，其中一张加入缺陷 |
| 数据标注 | 两张拼图变体，自定义 person/cat 类别，SAM 批量标注、人工审核和 COCO/YOLO ZIP |

Windows PowerShell 从项目根目录运行：

```powershell
.\scripts\install_vision.ps1 -Profile all
.venv\Scripts\python.exe -m scripts.models grounding-dino sam2 depth-anything mobilenet
.venv\Scripts\python.exe -m scripts.demo_media
```

室内原图为 Jarosław Ceborski 的 CC0 图片。准备脚本还会生成质检和标注样本。当 Wikimedia 交通素材不可达时，可将有使用权限的本地交通片段传入 `scripts.demo_media --traffic-source PATH`。本次测试使用 Supervision 官方公开演示资产 `vehicles.mp4` 的前 8 秒，转码为 H.264。该上游媒体和转码产物存放在本机忽略目录。 [室内图片](https://commons.wikimedia.org/wiki/File:Living_room_(Unsplash).jpg) · [默认交通图片来源与 CC BY 3.0 许可](https://commons.wikimedia.org/wiki/File:Street_traffic.webm) · [Supervision 车辆媒体](https://media.roboflow.com/supervision/video-examples/vehicles.mp4)

下载 COLMAP 官方 Gerrard Hall 样例 ZIP 到本地，执行：

```powershell
.venv\Scripts\python.exe -m scripts.prepare_sfm var/fixtures/gerrard-hall.zip
```

重建输入为归档内 `IMG_2331.JPG` 至 `IMG_2335.JPG`，调整最长边不超过 1400 像素。脚本仅在校验图像条目的字节数与 CRC 后提取。上游数据与衍生样本用作本地测试，保留在 `var/fixtures`。 [COLMAP 数据集](https://colmap.github.io/datasets.html) · [官方归档下载](https://github.com/colmap/colmap/releases/download/3.11.1/gerrard-hall.zip)

启动后可用 `python -m scripts.verify_workflows` 走 REST、SSE 与下载接口。该脚本会解包验证 COCO 图像引用、类别、边界、RLE 长度和 YOLO 的类别及归一化坐标，写入 `var/step2-workflows.json`。Playwright 套件调用浏览器、查看器及下载链路。

## Step 4 真机结果

用 `python -m scripts.verify_workflows --output var/step4/demos.json` 可验证七条本地流程。 `var/step4-screens` 保存浏览器原图，`docs/assets/screenshots` 中的压缩图来自可分发的公共示例。独立的在线案例与视频需要先用隔离服务设置预算。 [验收记录](STEP4_ACCEPTANCE.md) · [演示媒体说明](README_DESIGN.md)
