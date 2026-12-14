#!/usr/bin/env bash
# Four independent eight-episode evaluations of the saved ACT 100k checkpoint.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
checkpoint="$project_dir/runs/act-100k-cpu-resume-01/checkpoints/100000/pretrained_model"
for seed in 1001 1002 1003 1004; do
  output="$project_dir/runs/eval-act-100k-gpu-seed-$seed"
  log="$project_dir/logs/eval-act-100k-gpu-seed-$seed.log"
  exit_file="$project_dir/logs/eval-act-100k-gpu-seed-$seed.exit"
  if [[ -e "$output" ]]; then echo "Refusing existing output: $output" >&2; exit 2; fi
  echo "Starting ACT 100k evaluation: seed=$seed episodes=8 physical_gpu=1"
  set +e
  N_EPISODES=8 "$project_dir/src/evaluate_combined_gpu_guard.sh" "$checkpoint" "$output" "$seed" >"$log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$exit_file"
  if [[ "$rc" -ne 0 ]]; then echo "Evaluation stopped at seed=$seed exit=$rc; preserving completed runs."; exit "$rc"; fi
  echo "Completed seed=$seed"
done
echo "All four held-out seed evaluations completed."
