#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
checkpoint="$project_dir/runs/act-105k-fresh-coloraug-seed44-4060-guarded-02/checkpoints/005000/pretrained_model"
[[ -s "$checkpoint/model.safetensors" ]] || { echo "Missing completed checkpoint: $checkpoint" >&2; exit 2; }
for seed in 1000 1001 1002 1003 1004; do
  output="$project_dir/runs/eval-act-105k-fresh-coloraug-seed44-4060-seed-$seed"
  log="$project_dir/logs/eval-act-105k-fresh-coloraug-seed44-4060-seed-$seed.log"
  [[ ! -e "$output" ]] || { echo "Refusing existing evaluation output: $output" >&2; exit 2; }
  if env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 N_EPISODES=8 SEED="$seed" timeout --signal=TERM --kill-after=20s 30m "$project_dir/src/evaluate_cpu.sh" "$checkpoint" "$output" > "$log" 2>&1; then
    echo 0 > "$project_dir/logs/eval-act-105k-fresh-coloraug-seed44-4060-seed-$seed.exit"
  else
    rc=$?; echo "$rc" > "$project_dir/logs/eval-act-105k-fresh-coloraug-seed44-4060-seed-$seed.exit"; exit "$rc"
  fi
done
