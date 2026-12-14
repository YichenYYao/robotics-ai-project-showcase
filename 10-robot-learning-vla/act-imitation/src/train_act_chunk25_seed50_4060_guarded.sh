#!/usr/bin/env bash
set -Eeuo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
run="act-105k-fresh-coloraug-chunk25-seed50-4060-run07"; out="$project_dir/runs/$run"; log="$project_dir/logs/$run.log"
[[ ! -e "$out" ]] || { echo "Refusing existing run: $out" >&2; exit 2; }
[[ -s "$project_dir/runs/act-100k-cpu-resume-01/checkpoints/100000/pretrained_model/model.safetensors" ]]
[[ -s "$project_dir/.cache/huggingface/hub/datasets--lerobot--pusht/snapshots/b1c3ecbae7f244acc039a3dbc255a00dad1372b9/meta/info.json" ]]
used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d "[:space:]")"; [[ "$used" =~ ^[0-9]+$ ]] && (( used < 1000 )) || { echo "Refusing launch: RTX4060 uses ${used:-unknown} MiB" >&2; exit 75; }
mkdir -p "$project_dir/logs"
export CUDA_VISIBLE_DEVICES=0 HF_HOME="$project_dir/.cache/huggingface" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
setsid timeout --signal=TERM --kill-after=20s 30m "$project_dir/.venv/bin/lerobot-train" \
 --config_path="$project_dir/configs/train-5000-fresh-coloraug-chunk25-seed50-4060-run07.json" --resume=false \
 --output_dir="$out" --job_name=act_pusht_chunk25_seed50_4060 --steps=5000 --save_freq=1000 \
 --batch_size=2 --seed=50 --policy.device=cuda:0 \
 --policy.pretrained_path="$project_dir/runs/act-100k-cpu-resume-01/checkpoints/100000/pretrained_model" \
 --policy.chunk_size=25 --policy.n_action_steps=25 --optimizer.lr=5e-6 \
 --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=3 \
 --dataset.image_transforms.random_order=false --policy.push_to_hub=false --wandb.enable=false > "$log" 2>&1 &
pid=$!;rc=0
while kill -0 "$pid" 2>/dev/null; do
 used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d "[:space:]")" || used=99999
 if [[ ! "$used" =~ ^[0-9]+$ ]] || (( used >= 7000 )); then echo "RTX4060 watchdog stopping only ACT run at ${used:-unknown} MiB" >> "$log"; kill -TERM -- "-$pid" 2>/dev/null||true;sleep 5;kill -KILL -- "-$pid" 2>/dev/null||true;rc=76;break;fi
 sleep 2
done
if wait "$pid";then :;else c=$?;((rc!=0))||rc=$c;fi
printf '\nexit_code=%s\n' "$rc" >> "$log"; exit "$rc"
