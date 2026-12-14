#!/usr/bin/env bash
# Start one project-owned process on physical GPU 1 and stop only this process group if total usage exceeds 20 GiB.
set -euo pipefail
if [[ $# -lt 2 ]]; then echo "usage: gpu_guard.sh MAX_MIB command [args...]" >&2; exit 2; fi
limit_mib="$1"; shift
gpu_index=1
used_mib="$(nvidia-smi -i "$gpu_index" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
if [[ ! "$used_mib" =~ ^[0-9]+$ ]] || (( used_mib >= limit_mib )); then
  echo "GPU guard refused launch: GPU $gpu_index currently uses ${used_mib:-unknown} MiB (limit ${limit_mib} MiB)." >&2
  exit 75
fi
setsid "$@" &
child_pid=$!
stop_child() { kill -TERM -- "-$child_pid" 2>/dev/null || true; sleep 3; kill -KILL -- "-$child_pid" 2>/dev/null || true; }
trap 'stop_child' INT TERM
while kill -0 "$child_pid" 2>/dev/null; do
  used_mib="$(nvidia-smi -i "$gpu_index" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
  if [[ ! "$used_mib" =~ ^[0-9]+$ ]] || (( used_mib >= limit_mib )); then
    echo "GPU guard stopping project process: GPU $gpu_index uses ${used_mib:-unknown} MiB (limit ${limit_mib} MiB)." >&2
    stop_child; wait "$child_pid" || true; exit 76
  fi
  sleep 2
done
wait "$child_pid"
