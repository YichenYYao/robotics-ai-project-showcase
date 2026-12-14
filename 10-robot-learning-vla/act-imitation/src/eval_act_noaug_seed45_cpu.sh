#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
checkpoint="$project_dir/runs/act-105k-fresh-noaug-seed45-4060-guarded-03/checkpoints/005000/pretrained_model"
[[ -s "$checkpoint/model.safetensors" ]] || { echo "Missing completed seed45 checkpoint: $checkpoint" >&2; exit 2; }
for eval_seed in 1000 1001 1002 1003 1004 1005 1006 1007 1008 1009; do
  output="$project_dir/runs/eval-act-noaug-seed45-seed${eval_seed}"
  log="$project_dir/logs/eval-act-noaug-seed45-seed${eval_seed}.log"
  [[ ! -e "$output" ]] || { echo "Refusing existing output: $output" >&2; exit 2; }
  if env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' HF_HOME="$project_dir/.cache/huggingface" HF_HUB_CACHE="$project_dir/.cache/huggingface/hub" HF_DATASETS_CACHE="$project_dir/.cache/huggingface/datasets" SDL_VIDEODRIVER=dummy WANDB_MODE=disabled SEED="$eval_seed" timeout --signal=TERM --kill-after=20s 20m "$project_dir/.venv/bin/lerobot-eval" --policy.type=act --policy.pretrained_path="$checkpoint" --policy.device=cpu --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=8 --seed="$eval_seed" --output_dir="$output" > "$log" 2>&1; then
    echo 0 > "$project_dir/logs/eval-act-noaug-seed45-seed${eval_seed}.exit"
  else
    rc=$?; echo "$rc" > "$project_dir/logs/eval-act-noaug-seed45-seed${eval_seed}.exit"; exit "$rc"
  fi
done
