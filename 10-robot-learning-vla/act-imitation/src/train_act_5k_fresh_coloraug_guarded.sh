#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
source_checkpoint="$project_dir/runs/act-100k-cpu-resume-01/checkpoints/100000/pretrained_model"
dataset="$project_dir/.cache/huggingface/hub/datasets--lerobot--pusht/snapshots/b1c3ecbae7f244acc039a3dbc255a00dad1372b9"
config="$project_dir/configs/train-5000-fresh-coloraug-100k.json"
run_dir="$project_dir/runs/act-105k-fresh-coloraug-3090-guarded-01"
if [[ -e "$run_dir" ]]; then echo "Refusing to reuse existing run: $run_dir" >&2; exit 2; fi
if [[ ! -s "$source_checkpoint/model.safetensors" || ! -s "$source_checkpoint/train_config.json" || ! -s "$dataset/meta/info.json" || ! -s "$config" ]]; then
  echo "Missing 100k checkpoint, pinned dataset, or experiment config." >&2; exit 2
fi
used_mib="$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
if [[ ! "$used_mib" =~ ^[0-9]+$ ]] || (( used_mib > 8000 )); then
  echo "Refusing to start: RTX 3090 currently uses ${used_mib:-unknown} MiB; need <=8000 MiB." >&2; exit 75
fi
export CUDA_VISIBLE_DEVICES=1 HF_HOME="$project_dir/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" WANDB_MODE=disabled
cd "$project_dir"
exec timeout --signal=TERM --kill-after=30s 2h "$project_dir/src/gpu_guard.sh" 20000 \
  "$project_dir/.venv/bin/lerobot-train" --config_path="$config" --resume=false \
  --output_dir="$run_dir" --job_name=act_pusht_5k_fresh_coloraug_seed43 \
  --steps=5000 --save_freq=1000 --batch_size=8 --seed=43 --policy.device=cuda:0 \
  --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=3 \
  --dataset.image_transforms.random_order=false --policy.push_to_hub=false --wandb.enable=false
