#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
checkpoint="${1:?pass the trained ACT checkpoint directory}"
output="${2:?pass a new evaluation output directory}"
episodes="${N_EPISODES:-8}"
seed="${SEED:-1000}"
if [[ -e "$output" ]]; then echo "Refusing to overwrite: $output" >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
export HF_HOME="$project_dir/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
exec "$project_dir/.venv/bin/lerobot-eval" \
  --policy.type=act --policy.pretrained_path="$checkpoint" --policy.device=cpu \
  --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes="$episodes" \
  --seed="$seed" --output_dir="$output"
