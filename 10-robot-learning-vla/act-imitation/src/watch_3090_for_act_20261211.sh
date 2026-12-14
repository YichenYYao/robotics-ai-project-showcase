#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
run_dir="$project_dir/runs/act-105k-fresh-coloraug-3090-guarded-01"
log="$project_dir/logs/watch-act-3090-20261211.log"
launch_log="$project_dir/logs/train-act-105k-fresh-coloraug-3090-guarded-01.log"
launch_pid="$project_dir/logs/train-act-105k-fresh-coloraug-3090-guarded-01.pid"
if [[ -e "$run_dir" || -e "$launch_pid" ]]; then
  echo "Refusing duplicate watcher launch; run output or launch pid already exists." | tee -a "$log"
  exit 2
fi
stable=0
while true; do
  used="$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]' || true)"
  util="$(nvidia-smi -i 1 --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d '[:space:]' || true)"
  if [[ "$used" =~ ^[0-9]+$ && "$util" =~ ^[0-9]+$ ]] && (( used <= 8000 && util <= 10 )); then
    stable=$((stable + 1))
    echo "$(date --iso-8601=seconds) GPU1 idle sample ${stable}/3: ${used} MiB, ${util}%" >> "$log"
  else
    stable=0
    echo "$(date --iso-8601=seconds) GPU1 busy; watching: ${used:-unknown} MiB, ${util:-unknown}%" >> "$log"
  fi
  if (( stable >= 3 )); then
    if [[ -e "$run_dir" ]]; then echo "$(date --iso-8601=seconds) run path exists; refusing overwrite" >> "$log"; exit 2; fi
    echo "$(date --iso-8601=seconds) idle confirmed; launching guarded ACT run" >> "$log"
    nohup bash "$project_dir/src/train_act_5k_fresh_coloraug_guarded.sh" > "$launch_log" 2>&1 </dev/null &
    echo "$!" > "$launch_pid"
    echo "$(date --iso-8601=seconds) training launcher PID $!" >> "$log"
    exit 0
  fi
  sleep 30
done
