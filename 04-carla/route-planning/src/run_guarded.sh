#!/usr/bin/env bash
set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CARLA_ROOT="${CARLA_ROOT:-$HOME/carla_0915}"
PYTHON="${PYTHON:-$HOME/miniforge3/envs/carla/bin/python}"
RUN_NAME="${1:-route-astar-01}"
PORT="${PORT:-2450}"
OUT="$PROJECT_DIR/runs/$RUN_NAME"
LOG="$PROJECT_DIR/logs/$RUN_NAME.log"
LIMIT_MIB="${GPU_TOTAL_LIMIT_MIB:-30000}"
mkdir -p "$PROJECT_DIR/logs"
if [[ -e "$OUT" ]]; then echo "Refusing existing run output: $OUT" >&2; exit 2; fi

setsid "$CARLA_ROOT/CarlaUE4.sh" -RenderOffScreen -quality-level=Low -carla-rpc-port="$PORT" \
  -carla-streaming-port="$((PORT+1))" -nosound -windowed -ResX=1280 -ResY=720 \
  >"$PROJECT_DIR/logs/$RUN_NAME-server.log" 2>&1 &
server_pid=$!
cleanup() { kill -TERM -- "-$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

ready=0
for _ in $(seq 1 90); do
  if timeout 6s "$PYTHON" -c "import carla; c=carla.Client('127.0.0.1',$PORT); c.set_timeout(3); print(c.get_server_version())" >/dev/null 2>&1; then
    ready=1; break
  fi
  sleep 2
done
if [[ $ready != 1 ]]; then echo "CARLA RPC did not become ready; see server log" | tee "$LOG"; exit 3; fi

setsid env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  "$PYTHON" "$PROJECT_DIR/src/run_route.py" --port "$PORT" --map Town10HD_Opt --output "$OUT" \
  >"$LOG" 2>&1 &
run_pid=$!
while kill -0 "$run_pid" 2>/dev/null; do
  state=$(ps -o stat= -p "$run_pid" 2>/dev/null | tr -d ' ')
  if [[ -z "$state" || "$state" == Z* ]]; then break; fi
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | awk '{s+=$1} END {print s+0}')
  if (( used > LIMIT_MIB )); then
    echo "WATCHDOG: total GPU memory ${used} MiB exceeded ${LIMIT_MIB} MiB; terminating this project process groups." | tee -a "$LOG"
    kill -TERM -- "-$run_pid" 2>/dev/null || true
    kill -TERM -- "-$server_pid" 2>/dev/null || true
    sleep 3
    kill -KILL -- "-$run_pid" 2>/dev/null || true
    kill -KILL -- "-$server_pid" 2>/dev/null || true
    wait "$run_pid" 2>/dev/null || true
    exit 137
  fi
  sleep 5
done
wait "$run_pid"
