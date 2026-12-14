#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN_ID="${GRPO_RUN_ID:-grpo-qwen05b-01}"
RUN="$ROOT/runs/$RUN_ID"
LOG="$ROOT/logs/$RUN_ID.log"
mkdir -p "$RUN" "$ROOT/logs"
total_gpu_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {printf "%d",s}'; }
used="$(total_gpu_mib)"
if (( used > 30000 )); then echo "GPU memory already ${used} MiB; did not start GRPO." | tee -a "$LOG"; exit 42; fi
echo "aggregate_gpu_memory_mib=$used; device=RTX3090; CUDA_VISIBLE_DEVICES=1" | tee -a "$LOG"
GRPO_RUN_DIR="$RUN" timeout --signal=TERM --kill-after=20s 3h env CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 "$ROOT/.venv-uv/bin/python" "$ROOT/src/train_grpo.py" >>"$LOG" 2>&1 &
child=$!; tripped=0
while kill -0 "$child" 2>/dev/null; do
 sleep 2; used="$(total_gpu_mib 2>/dev/null || echo 0)"
 if (( used > 30000 )); then
   echo "WATCHDOG: aggregate GPU memory ${used} MiB exceeded 30000; terminating this GRPO task." | tee -a "$LOG"
   pkill -TERM -P "$child" 2>/dev/null || true; kill -TERM "$child" 2>/dev/null || true; sleep 5
   pkill -KILL -P "$child" 2>/dev/null || true; kill -KILL "$child" 2>/dev/null || true; tripped=1; break
 fi
done
set +e; wait "$child"; rc=$?; set -e
if (( tripped )); then exit 42; fi
exit "$rc"
