#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv-uv/bin/python"
RUN="$ROOT/runs/sam21-baseplus-carla-01"
LOGDIR="$ROOT/logs"
mkdir -p "$RUN" "$LOGDIR"
LOG="$LOGDIR/sam21-baseplus-carla-01.log"
total_gpu_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {printf "%d",s}'; }
for attempt in 1 2; do
  now="$(total_gpu_mib)"
  if (( now > 30000 )); then echo "GPU memory already ${now} MiB; did not start project." | tee -a "$LOG"; exit 42; fi
  echo "attempt=$attempt aggregate_gpu_memory_mib=$now device=RTX3090/CUDA_VISIBLE_DEVICES=1" | tee -a "$LOG"
  timeout --signal=TERM --kill-after=20s 20m env CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 "$PY" "$ROOT/src/run_segmentation.py" \
    --image "$ROOT/input/carla-camera-frame.png" \
    --checkpoint "$ROOT/models/sam2.1_hiera_base_plus.pt" \
    --config "configs/sam2.1/sam2.1_hiera_b+.yaml" \
    --output "$RUN" >>"$LOG" 2>&1 &
  child=$!
  tripped=0
  while kill -0 "$child" 2>/dev/null; do
    sleep 2
    used="$(total_gpu_mib 2>/dev/null || echo 0)"
    if (( used > 30000 )); then
      echo "WATCHDOG: aggregate GPU memory reached ${used} MiB (>30000); terminating this SAM task." | tee -a "$LOG"
      pkill -TERM -P "$child" 2>/dev/null || true
      kill -TERM "$child" 2>/dev/null || true
      sleep 5
      pkill -KILL -P "$child" 2>/dev/null || true
      kill -KILL "$child" 2>/dev/null || true
      tripped=1
      break
    fi
  done
  set +e
  wait "$child"
  rc=$?
  set -e
  if (( tripped )); then exit 42; fi
  if (( rc == 124 && attempt == 1 )); then echo 'Timed out at 20 minutes; restarting once in a fresh inference process.' | tee -a "$LOG"; continue; fi
  exit "$rc"
done
