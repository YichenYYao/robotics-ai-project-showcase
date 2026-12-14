#!/usr/bin/env bash
set -Eeuo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
checkpoint="$project_dir/runs/act-105k-fresh-coloraug-seed49-4060-run06/checkpoints/005000/pretrained_model"
output="$project_dir/runs/eval-act-seed49-fixed-unseen20-h100-cuda4060-20261213"
used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d "[:space:]")"
[[ "$used" =~ ^[0-9]+$ ]] && (( used < 2500 )) || { echo "Refusing: local GPU memory ${used:-unknown} MiB" >&2; exit 75; }
test -s "$checkpoint/model.safetensors"; [[ ! -e "$output" ]] || { echo "Refusing existing output: $output" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HOME="$project_dir/.cache/huggingface"; export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
export ACT_FIXED_RESET_CONFIG="$project_dir/configs/seed49-fixed-unseen20-20261213.json"
mkdir -p "$project_dir/logs"
exec timeout --signal=TERM --kill-after=20s 15m "$project_dir/.venv/bin/python" "$project_dir/src/eval_act_fixed_reset_task.py" \
 --policy.type=act --policy.pretrained_path="$checkpoint" --policy.device=cuda --policy.n_action_steps=100 \
 --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=20 --eval.use_async_envs=false \
 --seed=2043 --output_dir="$output" --job_name=act_seed49_fixed20_h100_cuda4060 \
 > "$project_dir/logs/eval-act-seed49-fixed-unseen20-h100-cuda4060-20261213.log" 2>&1
