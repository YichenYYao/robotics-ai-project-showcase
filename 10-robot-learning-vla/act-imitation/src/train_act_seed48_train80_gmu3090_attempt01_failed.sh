#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
run_rel="runs/act-105k-train80pct-seed48-gmu3090-guarded-06"
run_dir="$project_dir/$run_rel"
config="$project_dir/configs/train-5000-train80pct-seed48-gmu3090-06.json"
[[ ! -e "$run_dir" ]] || { echo "Refusing existing run: $run_dir" >&2; exit 2; }
[[ -s "$project_dir/runs/act-100k-cpu-resume-01/checkpoints/100000/pretrained_model/model.safetensors" ]]
[[ -s "$project_dir/.cache/huggingface/hub/datasets--lerobot--pusht/snapshots/b1c3ecbae7f244acc039a3dbc255a00dad1372b9/meta/info.json" ]]
[[ -x "$project_dir/.venv/bin/lerobot-train" ]]
gpu_state() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'NR==2 {gpu=$1} {sum+=$1} END {if (gpu=="") exit 2; print gpu, sum}'; }
read -r gpu_used total_used < <(gpu_state)
if (( gpu_used >= 2500 || total_used >= 30000 )); then echo "Refusing launch: RTX3090=${gpu_used} MiB, combined=${total_used} MiB" >&2; exit 75; fi
mkdir -p "$project_dir/logs"
export CUDA_VISIBLE_DEVICES=1 HF_HOME="$project_dir/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$project_dir"
set +e
timeout --signal=TERM --kill-after=20s 3h bash -c '
 set -euo pipefail
 setsid "$1/.venv/bin/lerobot-train" --config_path="$1/configs/train-5000-train80pct-seed48-gmu3090-06.json" --resume=false --output_dir="$1/runs/act-105k-train80pct-seed48-gmu3090-guarded-06" --job_name=act_pusht_5k_train80pct_seed48_gmu3090_run06 --steps=5000 --save_freq=1000 --batch_size=2 --seed=48 --policy.device=cuda:0 --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=3 --dataset.image_transforms.random_order=false --policy.push_to_hub=false --wandb.enable=false &
 child=$!; trap "kill -TERM -- -$child 2>/dev/null || true; sleep 3; kill -KILL -- -$child 2>/dev/null || true" INT TERM
 while kill -0 "$child" 2>/dev/null; do
  read -r gpu_used total_used < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'NR==2 {gpu=$1} {sum+=$1} END {if (gpu=="") exit 2; print gpu, sum}') || { echo "Cannot read GPU memory; stopping own process." >&2; kill -TERM -- -$child 2>/dev/null || true; wait "$child" || true; exit 76; }
  if (( gpu_used >= 20000 || total_used >= 30000 )); then echo "GPU watchdog stopping own training: RTX3090=${gpu_used} MiB combined=${total_used} MiB" >&2; kill -TERM -- -$child 2>/dev/null || true; sleep 5; kill -KILL -- -$child 2>/dev/null || true; wait "$child" || true; exit 76; fi
  sleep 2
 done
 wait "$child"
' _ "$project_dir" > "$project_dir/logs/train-act-seed48-train80-guarded.log" 2>&1
rc=$?; printf '%s\n' "$rc" > "$project_dir/logs/train-act-seed48-train80-guarded.exit"; exit "$rc"
