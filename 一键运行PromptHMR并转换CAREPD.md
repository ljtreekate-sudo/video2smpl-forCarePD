# 一键运行 PromptHMR 视频重建 + CARE-PD 转换

本文档对应脚本：
- run_demo_video_and_convert.sh
- scripts/demo_video.py
- convert_prompthmr_to_carepd.py

## 你现在可以一键跑两个流程
Windows 下双击运行根目录下的 run_demo_video_and_convert.bat，WSL/Linux 下运行 run_demo_video_and_convert.sh，即可按顺序执行：
1. scripts/demo_video.py（生成 results.pkl）
2. convert_prompthmr_to_carepd.py（将 results.pkl 转成 CARE-PD 格式 pkl，可选导出 6D npz）

## WSL/Linux 运行方式

```bash
cd /mnt/d/pose2smpl/PromptHMR-main
source ~/miniconda3/etc/profile.d/conda.sh
conda activate phmr_pt2.6
chmod +x run_demo_video_and_convert.sh
./run_demo_video_and_convert.sh
```

如果你已经手动执行了 自己的虚拟环境，例如conda activate phmr2，脚本可直接运行。
如果希望脚本自己激活环境，可以在 run_demo_video_and_convert.sh 中把 ENV_NAME 改成你的环境名（例如 phmr_pt2.6）。

## 如何改输入输出路径
打开 run_demo_video_and_convert.sh（或 run_demo_video_and_convert.bat），修改顶部变量：

- INPUT_VIDEO：输入视频路径
- OUTPUT_ROOT：PromptHMR 输出根目录
- CAREPD_OUTPUT_PKL：CARE-PD pkl 输出路径（留空则默认输出到 当前视频结果目录/carepd.pkl）
- CAREPD_EXPORT_6D_NPZ：可选 6D npz 输出路径（留空则不导出）

示例：
- INPUT_VIDEO=data\\examples\\dance_1.mp4
- OUTPUT_ROOT=results_custom
- CAREPD_OUTPUT_PKL=results_custom\\dance_1\\carepd_custom.pkl
- CAREPD_EXPORT_6D_NPZ=results_custom\\dance_1\\carepd_6d.npz

## 常用参数说明
在 sh/bat 中还可以改：
- STATIC_CAMERA：true/false，是否启用静态相机模式
- RUN_VISER：true/false，是否打开 Viser（建议离线批处理时设为 false）
- VISER_SUBSAMPLE：可视化抽帧
- VISER_TOTAL：可视化最多帧数
- CAREPD_FPS：写入 CARE-PD 条目的 fps
- CAREPD_SUBJECT_PREFIX：subject id 前缀
- CAREPD_WALK_PREFIX：walk id 前缀
- CAREPD_SMOOTH_WINDOW：下肢平滑窗口，1 表示关闭
- CAREPD_UPDRS_GAIT：可选标签（0-3），留空表示无标签
- CAREPD_MEDICATION：可选标签，如 on/off，留空表示无标签
- CAREPD_OTHER：other 字段文本

## 纯命令行方式（不使用 bat）
也可以直接运行：

```bash
python scripts/demo_video.py \
  --input_video data/examples/video.mp4 \
  --output_root results \
  --run_convert \
  --carepd_output_pkl results/video/carepd.pkl \
  --carepd_export_6d_npz results/video/carepd_6d.npz
```

## 注意事项
- 若目标目录已存在 results.pkl，demo_video 会跳过重建；若带 --run_convert，仍会基于已有 results.pkl 执行 CARE-PD 转换。
- 若使用可视化（Viser），流程不会自动结束，会进入可视化循环。需要只做离线导出时，请使用：--no-run_viser

## WSL 网络问题排查

若遇到 `OSError: [Errno 101] Network is unreachable` 错误，通常是在下载相机标定模型时网络无法连接到 HuggingFace。

**快速解决方案**：使用 `STATIC_CAMERA="true"` 以跳过动态相机估计（默认已开启）。

若需要动态相机估计，请确认：
1. WSL 网络连接正常：在 WSL 中执行 `ping 8.8.8.8` 或 `curl https://huggingface.co`
2. 若网络正常但仍无法下载，可尝试设置代理或手动下载模型到 `~/.cache/torch/hub/checkpoints/`
3. 在 run_demo_video_and_convert.sh 中改 `STATIC_CAMERA="false"` 重试
