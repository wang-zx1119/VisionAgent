# 安装和部署

在项目根目录执行脚本。需要 uv、Node.js 20.19+ 或 22.12+（实测 Node.js 24），Linux 还需要 npm。CUDA 安装需要兼容 CUDA 12.8 的 NVIDIA 驱动以及数 GB 下载和磁盘空间。

## Windows

推荐使用 PowerShell 7。

```powershell
.\scripts\setup.ps1 -Profile cuda-low
.\scripts\start.ps1
.\scripts\stop.ps1
```

CPU 安装使用 `-Profile cpu`，标准 GPU 使用 `-Profile cuda`，远程模型安装使用 `-Profile remote`。Windows 脚本在缺少 npm 时在项目目录引导安装 npm。日志位于 `var/run/`。脚本只在没有 `.env` 时复制配置，更换安装 profile 后按需同步 `DEVICE`。

运行自动化 UI 测试时可用 `-TestMode` 和独立 `DATA_DIR`。测试模式有明显标识。升级现有数据前备份 `DATA_DIR`。保留 API 的单进程启动方式，使同一 SQLite 和图队列由同一协调器拥有。模型权重及 ONNX 输出继续位于模型目录。 [检查点](TASK_CHECKPOINTS.md) · [可选 ONNX 安装](INFERENCE_OPTIMIZATION.md)

## Linux

```sh
bash scripts/setup.sh cpu
PROVIDER_MODE=test bash scripts/start.sh
```

前台执行可用 Ctrl+C 停止服务。其他 profile 为 `cuda-low`、`cuda` 和 `remote`，端口用 `PORT` 设置。

## Docker

```sh
docker compose up --build
docker compose down
```

默认构建 CPU 镜像，端口映射至宿主机回环地址，SQLite 数据与媒体留在 Compose 卷中。宿主机上只需打开 `http://127.0.0.1:8765`。GPU 容器需要支持 GPU 透传的运行时、`TORCH_INDEX=cu128` 构建参数和与 Compose 一致的设备设置。Docker 本机运行情况记录于验收报告。

## 开启在线模式

填写项目根目录的 `.env`，配置 LLM 的 URL、模型名及所需密钥。需要 VLM 时填写对应三项。Windows 使用 `.\scripts\start.ps1`，Linux 使用 `bash scripts/start.sh`。服务读取环境变量时不会输出密钥。

## 可选视觉能力

Windows 使用 `scripts/install_vision.ps1 -Profile all`，Linux 使用 `bash scripts/install_vision.sh all`。也可选择 image、video、spatial、ocr 或 mcp。权重通过 `python -m scripts.models MODEL_ID` 或 Studio Model Manager 独立下载。MoGe 另有 `scripts/install_moge.ps1`，复用现有 PyTorch，安装固定源码的 v2 模型依赖。工业质检使用 MobileNet 和基础 OpenCV，安装该权重即可。

视频输出沿用采样帧，导出无音轨 H.264。可设置 `VISIONAGENT_FFMPEG` 使用已有可执行文件，也可由可选的 imageio-ffmpeg 提供。PyCOLMAP 使用内置 CPU 特征及增量映射，用户无需安装 COLMAP 命令行。Docker 保持基础 profile，可在自建镜像加装相同的可选锁文件。实际演示资产放在 `var/fixtures`，生成流程见 [示例指南](DEMO_GUIDE.md)。

## Step 4 安装复核

Windows 的 `setup.ps1` 通过 uv 项目环境安装 Python 3.12.16 与 CPU 或 CUDA 12.8 版 PyTorch。项目本地 npm CLI 可在全局 npm 不可用时使用。构建、检查、启动、停止可分别调用 `build.ps1`、`doctor.ps1`、`start.ps1`、`stop.ps1`。使用隔离 `DATA_DIR` 和 `-TestMode` 运行验收可保护日常会话。Windows 的两套干净安装通过；Linux 和 Docker 运行待具备对应宿主条件验证。 [验收](STEP4_ACCEPTANCE.md)
