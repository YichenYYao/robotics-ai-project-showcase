#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
run_dir="$project_dir/runs/act-105k-fresh-coloraug-seed49-4060-run06"
[[ ! -e "$run_dir" ]] || { echo "Refusing existing run: $run_dir" >&2; exit 2; }
[[ -s "$project_dir/runs/act-100k-cpu-resume-01/checkpoints/100000/pretrained_model/model.safetensors" ]]
[[ -s "$project_dir/.cache/huggingface/hub/datasets--lerobot--pusht/snapshots/b1c3ecbae7f244acc039a3dbc255a00dad1372b9/meta/info.json" ]]
used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
[[ "$used" =~ ^[0-9]+$ ]] && (( used < 1000 )) || { echo "Refusing launch: RTX4060 uses ${used:-unknown} MiB" >&2; exit 75; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME="$project_dir/.cache/huggingface" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$project_dir"
exec timeout --signal=TERM --kill-after=20s 30m "$project_dir/.venv/bin/lerobot-train" \
 --config_path="$project_dir/configs/train-5000-fresh-coloraug-seed49-4060-run06.json" --resume=false \
 --output_dir="$run_dir" --job_name=act_pusht_5k_fresh_coloraug_seed49_4060_run06 \
 --steps=5000 --save_freq=1000 --batch_size=2 --seed=49 --policy.device=cuda:0 \
 --policy.pretrained_path="$project_dir/runs/act-100k-cpu-resume-01/checkpoints/100000/pretrained_model" \
 --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=3 \
 --dataset.image_transforms.random_order=false --policy.push_to_hub=false --wandb.enable=false
