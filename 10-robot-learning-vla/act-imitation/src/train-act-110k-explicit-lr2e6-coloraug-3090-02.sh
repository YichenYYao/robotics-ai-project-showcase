#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
used_mib="$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d "[:space:]")"
if [[ ! "$used_mib" =~ ^[0-9]+$ ]] || (( used_mib > 8000 )); then echo "Refusing launch: RTX 3090 uses $used_mib MiB; limit 8000 MiB." >&2; exit 75; fi
export CUDA_VISIBLE_DEVICES=1 HF_HOME="$project_dir/.cache/huggingface" HF_HUB_CACHE="$project_dir/.cache/huggingface/hub" HF_DATASETS_CACHE="$project_dir/.cache/huggingface/datasets" WANDB_MODE=disabled
cd "$project_dir"
exec timeout --signal=TERM --kill-after=30s 30m "$project_dir/src/gpu_guard.sh" 20000 \
  "$project_dir/.venv/bin/lerobot-train" --config_path="$project_dir/configs/train-act-110k-explicit-lr2e6-coloraug-3090-02.json" --resume=false \
  --output_dir="$project_dir/runs/act-110k-explicit-lr2e6-coloraug-3090-02" --job_name=act-110k-explicit-lr2e6-coloraug-3090-02 --steps=5000 --save_freq=1000 \
  --batch_size=8 --seed=48 --policy.device=cuda:0 --policy.pretrained_path="$project_dir/runs/act-105k-fresh-coloraug-3090-guarded-01/checkpoints/005000/pretrained_model" \
  --optimizer.lr=2e-6 --scheduler.type=diffuser --scheduler.name=constant --scheduler.num_warmup_steps=0 \
  --use_policy_training_preset=false --dataset.image_transforms.enable=true --policy.push_to_hub=false --wandb.enable=false
