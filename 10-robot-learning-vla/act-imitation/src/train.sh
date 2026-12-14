#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
run_dir="$project_dir/runs/act-02"
if [[ -e "$run_dir" && -n "$(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite a nonempty run folder: $run_dir" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES=1
export HF_HOME="$project_dir/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export WANDB_MODE=disabled
exec "$project_dir/src/gpu_guard.sh" 20000 "$project_dir/.venv/bin/lerobot-train" \
  --dataset.repo_id=lerobot/pusht \
  --dataset.root="$project_dir/.cache/huggingface/hub/datasets--lerobot--pusht/snapshots/b1c3ecbae7f244acc039a3dbc255a00dad1372b9" \
  --dataset.revision=v3.0 --policy.type=act --output_dir="$run_dir" \
  --job_name=act_pusht_gmu_run01 --policy.device=cuda --policy.push_to_hub=false \
  --steps=1000 --batch_size=16 --seed=42 --wandb.enable=false
