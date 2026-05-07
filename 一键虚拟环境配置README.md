# PromptHMR Windows + WSL2 安装与运行说明
本文档默认使用仓库根目录下的 `setup_promptHMR_windows_wsl.bat`。

## 1. 为什么推荐这个 bat
- 自动查找 WSL 里的 `conda.sh`，不再写死路径。
- 新增 `check` 模式，可以先检查仓库里哪些数据已经齐了。
- `setup` 会按缺失情况补齐，而不是每次都直接调用完整 `install.sh`。
- 会检查更多运行必需文件：
  `SMPL`、`SMPL-X`、补充 body model 文件、`pretrain` 权重、`yolo11x.pt`、world-video wheels。
- 允许通过第二个参数指定输入视频。
- 在 `setup` 和 `run` 前会检查：
  `wsl` 是否存在、目标发行版是否可用、WSL 内是否有 `git/wget/unzip/ffmpeg`。
- 在 `run` 前会检查 WSL 里是否能识别 NVIDIA GPU。

## 2. 装前准备
### 2.1 硬件和系统
- Windows 10 或 Windows 11
- NVIDIA 独显
- 能在 WSL2 中使用 GPU
- 建议至少 100GB 可用磁盘空间

说明：
- 这个项目的视频 world-coordinate 流程依赖 `linux_x86_64.whl`，不适合直接在原生 Windows Python 中安装。
- 如果没有 NVIDIA GPU，`demo_video.py` 基本无法正常跑通，因为仓库里大量代码是直接 `.cuda()`。

### 2.2 Windows 侧需要提前安装
- 最新 NVIDIA 显卡驱动
- WSL2
- Ubuntu 发行版

推荐在 Windows PowerShell 中执行：
```powershell
wsl --install -d Ubuntu
```
安装后先重启电脑，再第一次打开 Ubuntu，完成用户名和密码初始化。

### 2.3 WSL Ubuntu 里需要提前安装
- `git`
- `wget`
- `unzip`
- `ffmpeg`
- `Miniconda` 或 `Anaconda`

推荐在 Ubuntu 里执行：
```bash
sudo apt update
sudo apt install -y git wget unzip ffmpeg
```

## 2.4 如何在 WSL 里安装 Miniconda
如果电脑的 WSL 里还没有 conda，先执行：
```bash
cd ~
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

安装过程中：
- 输入 `yes` 同意协议
- 安装目录直接回车即可
- 当提示是否初始化 conda 时，输入 `yes`

安装完成后关闭 Ubuntu，再重新打开，然后检查：
```bash
conda --version
```
如果能看到版本号，说明 conda 已可用。

## 3. bat 的使用方式
在 Windows 里，进入仓库根目录后执行：
```bat
setup_promptHMR_windows_wsl.bat check
```
用于检查本地仓库的数据状态。

创建环境并安装依赖：
```bat
setup_promptHMR_windows_wsl.bat setup
```

安装完成后运行默认视频：
```bat
setup_promptHMR_windows_wsl.bat run
```

如果你已经进入 WSL（例如提示符是 `phmr2@...:/mnt/d/...`），不要直接执行 `.bat`。
在 WSL 里请改用：
```bash
cd /mnt/d/pose2smpl/PromptHMR-main
chmod +x run_demo_video_and_convert.sh
./run_demo_video_and_convert.sh
```

一条龙执行：
```bat
setup_promptHMR_windows_wsl.bat all
```

运行你自己的视频：
```bat
setup_promptHMR_windows_wsl.bat run data/examples/video2.mp4
```

注意：
- 第二个参数是相对仓库根目录的路径。
- 默认 `run` 会附带 `--no-run-viser`，即先跑推理，不自动打开交互可视化。

## 4. 从零开始的推荐操作顺序

### 第 1 步：Windows 安装 WSL2
在 PowerShell 中执行：
```powershell
wsl --install -d Ubuntu
```
重启后打开 Ubuntu，完成初始化。

### 第 2 步：在 Windows 检查显卡驱动
在 Windows PowerShell 中执行：
```powershell
nvidia-smi
```
如果命令不存在或报错，先安装或更新 NVIDIA 驱动。

### 第 3 步：在 Ubuntu 安装基础工具
```bash
sudo apt update
sudo apt install -y git wget unzip ffmpeg
```

### 第 4 步：在 Ubuntu 安装 Miniconda
```bash
cd ~
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```
安装后重新打开 Ubuntu，再检查：
```bash
conda --version
```

### 第 5 步：把 `PromptHMR-main` 复制到电脑

建议复制完整目录，包括：
- `scripts/`
- `pipeline/`
- `prompt_hmr/`
- `data/`
- `python_libs/`
- `setup_promptHMR_windows_wsl.bat`

如果不复制 `data/`，后续下载时间会很长。

### 第 6 步：先做仓库检查

在 Windows 命令行或 PowerShell 中，切换到仓库目录后执行：

```bat
setup_promptHMR_windows_wsl.bat check
```

### 第 7 步：创建新环境并安装依赖

```bat
setup_promptHMR_windows_wsl.bat setup
```

这个阶段会做几件事：
- 检查 WSL 是否可用
- 检查 WSL 里有没有 conda
- 创建 `phmr_pt2.6` 环境
- 安装 PyTorch 2.6 / torchvision 0.21
- 安装 `requirements.txt`
- 安装 `chumpy`
- 安装 `xformers`
- 如果仓库里缺少模型文件，再自动下载缺失内容
- 安装 `data/wheels` 里的 Linux wheel
如果缺少 SMPL / SMPL-X，脚本会在 WSL 里调用原始 `fetch_smplx.sh`，这时需要输入smpl官网的账号密码。

### 第 8 步：运行示例视频
```bat
setup_promptHMR_windows_wsl.bat run
```

默认输入是：
```text
data/examples/video2.mp4
```

结果会输出到：
```text
results/video2/
```

## 5. 这份 bat 目前还没有覆盖的内容
虽然现在这份脚本已经比旧版稳很多，但还有这些边界情况没有完全自动化：

- 不会自动安装 WSL 本身，只会检查并报错提示
- 不会自动安装 Miniconda，只会检查 conda 是否存在
- 不会自动安装 Windows NVIDIA 驱动
- 不会自动判断你的输入视频是否应该加 `--static_camera`
- 不会自动下载 BEDLAM2 的额外视频 checkpoint
- 不会自动配置 `data_config.py` 里的评测数据路径
- 不提供单独的 `fetch` 模式；因为现在 `setup` 已经会按缺失情况自动补齐

## 6. 常见问题

### 6.1 `setup` 时报 conda 找不到
说明 WSL 里还没有安装 Miniconda/Anaconda，或者 shell 初始化没完成。  
先按本文第 3 节安装 conda，再重新打开 Ubuntu。

### 6.2 `run` 时报 GPU 不可用
请依次检查：
1. Windows 里 `nvidia-smi` 是否正常
2. WSL 里 `nvidia-smi` 是否正常
3. 是否使用的是 WSL2 而不是 WSL1

### 6.3 缺少 SMPL / SMPL-X 文件
需要注册并登录：
- `https://smpl-x.is.tue.mpg.de`
- `https://smpl.is.tue.mpg.de`

### 6.4 只想检查当前仓库，不想先配 WSL
可以直接运行：
```bat
setup_promptHMR_windows_wsl.bat check
```

`check` 模式不依赖 WSL，可先看本地文件是否齐全。
