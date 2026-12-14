#!/usr/bin/env bash
set -Eeuo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
checkpoint="$project_dir/runs/act-110k-explicit-lr2e6-coloraug-3090-02/checkpoints/005000/pretrained_model"
test -x "$project_dir/.venv/bin/lerobot-eval"
test -s "$checkpoint/model.safetensors"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HOME="$project_dir/.cache/huggingface" HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
for seed in 1023 1024 1025 1026; do
  for horizon in 100 25; do
    run="eval-act-110k-explicit-lr2e6-horizon${horizon}-seed${seed}-validation4"
    output="$project_dir/runs/$run"
    [[ ! -e "$output" ]] || { echo "Refusing existing run: $output" >&2; exit 2; }
    mkdir -p "$project_dir/logs"
    timeout --signal=TERM --kill-after=30s 15m "$project_dir/.venv/bin/lerobot-eval" \
      --policy.type=act --policy.pretrained_path="$checkpoint" --policy.device=cpu --policy.n_action_steps="$horizon" \
      --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=5 \
      --eval.use_async_envs=false --seed="$seed" --output_dir="$output" --job_name="act_h${horizon}_seed${seed}_cpu" \
      >"$project_dir/logs/$run.log" 2>&1
done; done
