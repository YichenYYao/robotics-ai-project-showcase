#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
for train_seed in 43 44; do
  if [[ "$train_seed" == 43 ]]; then
    checkpoint="$project_dir/runs/act-105k-fresh-coloraug-3090-guarded-01/checkpoints/005000/pretrained_model"
  else
    checkpoint="$project_dir/runs/act-105k-fresh-coloraug-seed44-4060-guarded-02/checkpoints/005000/pretrained_model"
  fi
  [[ -s "$checkpoint/model.safetensors" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 2; }
  for eval_seed in 1005 1006 1007 1008 1009; do
    output="$project_dir/runs/eval-act-te001-train${train_seed}-seed${eval_seed}"
    log="$project_dir/logs/eval-act-te001-train${train_seed}-seed${eval_seed}.log"
    [[ ! -e "$output" ]] || { echo "Refusing existing output: $output" >&2; exit 2; }
    if env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' HF_HOME="$project_dir/.cache/huggingface" HF_HUB_CACHE="$project_dir/.cache/huggingface/hub" HF_DATASETS_CACHE="$project_dir/.cache/huggingface/datasets" SDL_VIDEODRIVER=dummy WANDB_MODE=disabled SEED="$eval_seed" timeout --signal=TERM --kill-after=20s 20m "$project_dir/.venv/bin/lerobot-eval" --policy.type=act --policy.pretrained_path="$checkpoint" --policy.device=cpu --policy.temporal_ensemble_coeff=0.01 --policy.n_action_steps=1 --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=8 --seed="$eval_seed" --output_dir="$output" > "$log" 2>&1; then
      echo 0 > "$project_dir/logs/eval-act-te001-train${train_seed}-seed${eval_seed}.exit"
    else
      rc=$?; echo "$rc" > "$project_dir/logs/eval-act-te001-train${train_seed}-seed${eval_seed}.exit"; exit "$rc"
    fi
  done
done
