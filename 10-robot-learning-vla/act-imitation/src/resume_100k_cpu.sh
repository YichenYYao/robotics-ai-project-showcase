#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
source_checkpoint="$project_dir/runs/act-100k-resume-01/checkpoints/090000/pretrained_model"
run_dir="$project_dir/runs/act-100k-cpu-resume-01"
if [[ -e "$run_dir" ]]; then
  echo "Refusing to reuse an existing run folder: $run_dir" >&2
  exit 2
fi
if [[ ! -f "$source_checkpoint/train_config.json" ]]; then
  echo "Missing source checkpoint config: $source_checkpoint" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export HF_HOME="$project_dir/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export WANDB_MODE=disabled
exec timeout --signal=TERM --kill-after=30s 3h "$project_dir/.venv/bin/lerobot-train" \
  --config_path="$source_checkpoint/train_config.json" \
  --resume=true --output_dir="$run_dir" --policy.device=cpu \
  --job_name=act_pusht_gmu_100k_cpu_resume01 --steps=100000 --save_freq=10000
