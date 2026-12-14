#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$HOME/robotics/IsaacLab/.venv/bin/python"
DATASET="$HOME/Robotics-AI-Portfolio/03-isaac-sim-lab/synthetic-data/runs/gmu-04-pathtrace/dataset"
if [[ ! -f "$DATASET/manifest.json" ]]; then
  DATASET="$HOME/Robotics-AI-Portfolio/03-isaac-sim-lab/synthetic-data/results/runs/gmu-04-pathtrace/dataset"
fi
RUN_ID="${RUN_ID:-gmu-cpu-run-01}"
[[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || { echo 'invalid run id'; exit 23; }
RUN="$ROOT/results/$RUN_ID"
mkdir -p "$ROOT/results"
exec 9>"$ROOT/results/rgbd-run.lock"
flock -n 9 || { echo 'another RGB-D run owns this project lock'; exit 20; }
if [[ -e "$RUN" ]]; then echo 'refusing to overwrite existing run'; exit 21; fi
[[ -f "$DATASET/manifest.json" ]] || { echo 'preserved source dataset is missing'; exit 22; }
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
nice -n 10 "$PY" "$ROOT/src/run_pose_pipeline.py" --dataset "$DATASET" --run-dir "$RUN" >"$RUN.run.log" 2>&1 || {
  code=$?; mv "$RUN.run.log" "$ROOT/results/$RUN_ID-failed.log"; exit "$code";
}
mv "$RUN.run.log" "$RUN/run.log"
