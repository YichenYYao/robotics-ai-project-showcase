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
    output="$project_dir/runs/eval-act-generalization-train${train_seed}-test${eval_seed}"
    log="$project_dir/logs/eval-act-generalization-train${train_seed}-test${eval_seed}.log"
    [[ ! -e "$output" ]] || { echo "Refusing existing output: $output" >&2; exit 2; }
    if env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 N_EPISODES=8 SEED="$eval_seed" timeout --signal=TERM --kill-after=20s 20m "$project_dir/src/evaluate_cpu.sh" "$checkpoint" "$output" > "$log" 2>&1; then
      echo 0 > "$project_dir/logs/eval-act-generalization-train${train_seed}-test${eval_seed}.exit"
    else
      rc=$?; echo "$rc" > "$project_dir/logs/eval-act-generalization-train${train_seed}-test${eval_seed}.exit"; exit "$rc"
    fi
  done
done
