#!/usr/bin/env bash
# Evaluate ACT on physical GPU 1 (RTX 3090), stopping only this process group
# if that card reaches 20,000 MiB or combined workstation GPU use reaches 30,000 MiB.
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
checkpoint="${1:?checkpoint directory required}"
output="${2:?new output directory required}"
seed="${3:-1000}"
episodes="${N_EPISODES:-8}"
gpu_index=1
gpu_limit=20000
combined_limit=30000
if [[ -e "$output" ]]; then echo "Refusing to overwrite: $output" >&2; exit 2; fi
memory_state() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk -v idx="$gpu_index" 'NR==idx+1 {g=$1} {s+=$1} END {if (g=="") exit 2; print g, s}'
}
read -r gpu_used total_used < <(memory_state)
if (( gpu_used >= gpu_limit || total_used >= combined_limit )); then
  echo "GPU guard refused launch: GPU${gpu_index}=${gpu_used}MiB total=${total_used}MiB" >&2
  exit 75
fi
export CUDA_VISIBLE_DEVICES="$gpu_index" SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
export HF_HOME="$project_dir/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
setsid timeout --signal=TERM --kill-after=15s 12m \
  "$project_dir/.venv/bin/lerobot-eval" \
  --policy.type=act --policy.pretrained_path="$checkpoint" --policy.device=cuda \
  --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes="$episodes" \
  --seed="$seed" --output_dir="$output" &
child_pid=$!
stop_child() {
  kill -TERM -- "-$child_pid" 2>/dev/null || true
  sleep 3
  kill -KILL -- "-$child_pid" 2>/dev/null || true
}
trap 'stop_child' INT TERM
while kill -0 "$child_pid" 2>/dev/null; do
  if ! read -r gpu_used total_used < <(memory_state); then
    echo "GPU guard stopping ACT: could not read GPU memory" >&2
    stop_child; wait "$child_pid" || true; exit 76
  fi
  if (( gpu_used >= gpu_limit || total_used >= combined_limit )); then
    echo "GPU guard stopping ACT: GPU${gpu_index}=${gpu_used}MiB total=${total_used}MiB" >&2
    stop_child; wait "$child_pid" || true; exit 76
  fi
  sleep 2
done
wait "$child_pid"
