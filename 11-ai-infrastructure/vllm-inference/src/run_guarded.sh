#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN="$ROOT/results/gmu-3090-transformers-run-04"
PY="$HOME/robotics/IsaacLab/.venv/bin/python"
MODEL="$(find "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots" -mindepth 1 -maxdepth 1 -type d | head -1)"
mkdir -p "$RUN"
exec 9>"$RUN/run.lock"
flock -n 9 || { echo 'another portfolio run already owns this project lock'; exit 20; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1 | tr -d ' '; }
start_free="$(free_mib)"
if (( start_free < 12000 )); then
  echo "ABORT: RTX 3090 free memory ${start_free} MiB is below 12000 MiB launch threshold" | tee "$RUN/guard.log"
  exit 21
fi
if [[ -z "$MODEL" || ! -f "$MODEL/model.safetensors" ]]; then echo 'cached Qwen model snapshot missing' | tee "$RUN/guard.log"; exit 22; fi
echo "start_gpu=1 (RTX 3090); launch_free_mib=$start_free; min_free_mib=8192; process_cap_fraction=0.15; max_runtime_seconds=600" | tee "$RUN/guard.log"
printf 'elapsed_s,stage,rtx3090_free_mib,torch_peak_allocated_mib,torch_peak_reserved_mib\n' > "$RUN/resource-samples.csv"
sample_resources() {
  local stage="$1" f h a r
  f="$(free_mib)"
  h="$(curl -fsS --max-time 1 http://127.0.0.1:8765/health 2>/dev/null || echo '{}')"
  a="$(sed -n 's/.*"peak_allocated_bytes":\([0-9]*\).*/\1/p' <<< "$h")"; a="${a:-0}"; a=$((a/1048576))
  r="$(sed -n 's/.*"peak_reserved_bytes":\([0-9]*\).*/\1/p' <<< "$h")"; r="${r:-0}"; r=$((r/1048576))
  printf '%s,%s,%s,%s,%s\n' "$SECONDS" "$stage" "$f" "$a" "$r" >> "$RUN/resource-samples.csv"
}
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
"$PY" "$ROOT/src/server.py" --model "$MODEL" --run-dir "$RUN" --host 127.0.0.1 --port 8765 >"$RUN/server.log" 2>&1 &
SERVER_PID=$!
CLIENT_PID=""
cleanup() {
  [[ -z "$CLIENT_PID" ]] || kill "$CLIENT_PID" 2>/dev/null || true
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
deadline=$((SECONDS+600))
ready=0
while (( SECONDS < deadline )); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo 'server exited before ready' | tee -a "$RUN/guard.log"; exit 23; fi
  now_free="$(free_mib)"
  sample_resources startup
  if (( now_free < 8192 )); then echo "WATCHDOG_ABORT: RTX 3090 free memory fell to ${now_free} MiB before benchmark" | tee -a "$RUN/guard.log"; exit 24; fi
  if curl -fsS http://127.0.0.1:8765/health >"$RUN/health.json" 2>/dev/null; then ready=1; break; fi
  sleep 2
done
if (( ready == 0 )); then echo 'WATCHDOG_ABORT: service startup exceeded 600 seconds' | tee -a "$RUN/guard.log"; exit 25; fi
"$PY" "$ROOT/src/benchmark_client.py" --out "$RUN/benchmark.json" --repeats 4 >"$RUN/client.log" 2>&1 &
CLIENT_PID=$!
while state="$(ps -o stat= -p "$CLIENT_PID" 2>/dev/null || true)" && [[ -n "$state" && "$state" != Z* ]]; do
  now_free="$(free_mib)"
  sample_resources benchmark
  if (( now_free < 8192 )); then echo "WATCHDOG_ABORT: RTX 3090 free memory fell to ${now_free} MiB" | tee -a "$RUN/guard.log"; exit 26; fi
  health_json="$(curl -fsS --max-time 1 http://127.0.0.1:8765/health 2>/dev/null || echo '{}')"
  allocated="$(sed -n 's/.*"peak_allocated_bytes":\([0-9]*\).*/\1/p' <<< "$health_json")"; allocated="${allocated:-0}"; allocated=$((allocated/1048576))
  reserved="$(sed -n 's/.*"peak_reserved_bytes":\([0-9]*\).*/\1/p' <<< "$health_json")"; reserved="${reserved:-0}"; reserved=$((reserved/1048576))
  if (( allocated > 4096 || reserved > 4096 )); then echo "WATCHDOG_ABORT: portfolio torch peak allocated/reserved ${allocated}/${reserved} MiB exceeded 4096 MiB" | tee -a "$RUN/guard.log"; exit 27; fi
  if (( SECONDS >= deadline )); then echo 'WATCHDOG_ABORT: total run exceeded 600 seconds' | tee -a "$RUN/guard.log"; exit 28; fi
  sleep 2
done
wait "$CLIENT_PID"; CLIENT_PID=""
echo "PASS: benchmark completed; peak GPU memory stayed below the watchdog cap; final_free_mib=$(free_mib)" | tee -a "$RUN/guard.log"
