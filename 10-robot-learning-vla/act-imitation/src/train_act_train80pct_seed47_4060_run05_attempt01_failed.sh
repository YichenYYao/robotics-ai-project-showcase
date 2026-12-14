#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
run_rel="runs/act-105k-train80pct-seed47-4060-guarded-05"
run_dir="$project_dir/$run_rel"
config="$project_dir/configs/train-5000-train80pct-seed47-4060-run05.json"
[[ ! -e "$run_dir" ]] || { echo "Refusing existing run: $run_dir" >&2; exit 2; }
[[ -s "$project_dir/runs/act-100k-cpu-resume-01/checkpoints/100000/pretrained_model/model.safetensors" ]]
[[ -s "$project_dir/.cache/huggingface/hub/datasets--lerobot--pusht/snapshots/b1c3ecbae7f244acc039a3dbc255a00dad1372b9/meta/info.json" ]]
[[ -x "$project_dir/.venv/bin/lerobot-train" ]]
used_mib="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
if [[ ! "$used_mib" =~ ^[0-9]+$ ]] || (( used_mib >= 2500 )); then echo "Refusing launch: local GPU memory used ${used_mib:-unknown} MiB; launch ceiling 2500 MiB." >&2; exit 75; fi
mkdir -p "$project_dir/logs"
export CUDA_VISIBLE_DEVICES=0 HF_HOME="$project_dir/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export WANDB_MODE=disabled OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$project_dir"
set +e
timeout --signal=TERM --kill-after=20s 3h bash -c '
 set -euo pipefail
 setsid "$1/.venv/bin/lerobot-train" --config_path="$1/configs/train-5000-train80pct-seed47-4060-run05.json" --resume=false --output_dir="$1/runs/act-105k-train80pct-seed47-4060-guarded-05" --job_name=act_pusht_5k_train80pct_seed47_4060_run05 --steps=5000 --save_freq=1000 --batch_size=2 --seed=47 --policy.device=cuda:0 --dataset.episodes="$(python3 -c "import json; print(",".join(map(str,json.load(open(\"$1/configs/train-5000-train80pct-seed47-4060-run05.json\"))[\"dataset\"][\"episodes\"])) )")" --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=3 --dataset.image_transforms.random_order=false --policy.push_to_hub=false --wandb.enable=false &
 child=$!; trap "kill -TERM -- -$child 2>/dev/null || true; sleep 3; kill -KILL -- -$child 2>/dev/null || true" INT TERM
 while kill -0 "$child" 2>/dev/null; do
  used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d "[:space:]")"
  if [[ ! "$used" =~ ^[0-9]+$ ]] || (( used >= 7000 )); then echo "GPU watchdog stopping training at ${used:-unknown} MiB (whole-card cap 7000 MiB)." >&2; kill -TERM -- -$child 2>/dev/null || true; sleep 5; kill -KILL -- -$child 2>/dev/null || true; wait "$child" || true; exit 76; fi
  sleep 2
 done
 wait "$child"
' _ "$project_dir" > "$project_dir/logs/train-act-train80pct-seed47-4060.log" 2>&1
rc=$?; printf '%s\n' "$rc" > "$project_dir/logs/train-act-train80pct-seed47-4060.exit"; exit "$rc"
