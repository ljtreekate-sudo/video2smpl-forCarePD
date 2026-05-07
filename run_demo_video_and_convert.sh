#!/usr/bin/env bash
set -euo pipefail

# =========================
# PromptHMR -> CARE-PD 一键运行 (WSL/Linux)
# 修改下面变量即可自定义输入输出路径
# =========================
INPUT_VIDEO="data/examples/video2.mp4"
OUTPUT_ROOT="results"
STATIC_CAMERA="true"
RUN_VISER="false"
VISER_SUBSAMPLE="1"
VISER_TOTAL="1500"

# CARE-PD 转换参数
CAREPD_OUTPUT_PKL=""
CAREPD_EXPORT_6D_NPZ=""
CAREPD_FPS="30"
CAREPD_SUBJECT_PREFIX="prompthmr"
CAREPD_WALK_PREFIX="video"
CAREPD_SMOOTH_WINDOW="1"
CAREPD_UPDRS_GAIT=""
CAREPD_MEDICATION=""
CAREPD_OTHER="converted_from_prompthmr"

# 可选：自动激活 conda 环境（若你已手动 conda activate，可忽略）
#ENV_NAME="phmr_pt2.6"
ENV_NAME=""
if [[ -n "${ENV_NAME}" ]]; then
  if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
  elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
  fi
  conda activate "${ENV_NAME}"
fi

cmd=(
  python scripts/demo_video.py
  --input_video "$INPUT_VIDEO"
  --output_root "$OUTPUT_ROOT"
  --run_convert
  --viser_subsample "$VISER_SUBSAMPLE"
  --viser_total "$VISER_TOTAL"
  --carepd_fps "$CAREPD_FPS"
  --carepd_subject_prefix "$CAREPD_SUBJECT_PREFIX"
  --carepd_walk_prefix "$CAREPD_WALK_PREFIX"
  --carepd_smooth_window "$CAREPD_SMOOTH_WINDOW"
  --carepd_other "$CAREPD_OTHER"
)

if [[ "${STATIC_CAMERA,,}" == "true" ]]; then
  cmd+=(--static_camera)
fi

if [[ "${RUN_VISER,,}" == "true" ]]; then
  cmd+=(--run_viser)
else
  cmd+=(--no-run_viser)
fi

if [[ -n "$CAREPD_OUTPUT_PKL" ]]; then
  cmd+=(--carepd_output_pkl "$CAREPD_OUTPUT_PKL")
fi

if [[ -n "$CAREPD_EXPORT_6D_NPZ" ]]; then
  cmd+=(--carepd_export_6d_npz "$CAREPD_EXPORT_6D_NPZ")
fi

if [[ -n "$CAREPD_UPDRS_GAIT" ]]; then
  cmd+=(--carepd_updrs_gait "$CAREPD_UPDRS_GAIT")
fi

if [[ -n "$CAREPD_MEDICATION" ]]; then
  cmd+=(--carepd_medication "$CAREPD_MEDICATION")
fi

echo "Running: ${cmd[*]}"
"${cmd[@]}"
