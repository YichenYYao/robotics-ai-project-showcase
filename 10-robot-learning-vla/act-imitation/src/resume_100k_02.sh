#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
source_checkpoint="$project_dir/runs/act-100k-resume-01/checkpoints/090000/pretrained_model"
run_dir="$project_dir/runs/act-100k-resume-02"
if [[ -e "$run_dir" ]]; then
  echo "Refusing to reuse an existing run folder: $run_dir" >&2
  exit 2
fi
if [[ ! -f "$source_checkpoint/train_config.json" ]]; then
  echo "Missing source checkpoint config: $source_checkpoint" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES=1
export HF_HOME="$project_dir/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export WANDB_MODE=disabled
exec "$project_dir/src/gpu_guard.sh" 20000 "$project_dir/.venv/bin/lerobot-train" \
  --config_path="$source_checkpoint/train_config.json" \
  --resume=true --output_dir="$run_dir" \
  --job_name=act_pusht_gmu_100k_resume02 --steps=100000 --save_freq=10000
