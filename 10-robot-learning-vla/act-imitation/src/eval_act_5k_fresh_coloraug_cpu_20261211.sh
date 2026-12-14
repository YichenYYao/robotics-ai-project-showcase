#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
checkpoint="$project_dir/runs/act-105k-fresh-coloraug-3090-guarded-01/checkpoints/005000/pretrained_model"
for seed in 1000 1001 1002 1003 1004; do
  output="$project_dir/runs/eval-act-105k-fresh-coloraug-seed-$seed"
  log="$project_dir/logs/eval-act-105k-fresh-coloraug-seed-$seed.log"
  if [[ -e "$output" ]]; then echo "Refusing existing output: $output" >&2; exit 2; fi
  if env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 N_EPISODES=8 SEED="$seed" "$project_dir/src/evaluate_cpu.sh" "$checkpoint" "$output" > "$log" 2>&1; then
    echo 0 > "$project_dir/logs/eval-act-105k-fresh-coloraug-seed-$seed.exit"
  else
    rc=$?; echo "$rc" > "$project_dir/logs/eval-act-105k-fresh-coloraug-seed-$seed.exit"; exit "$rc"
  fi
done
