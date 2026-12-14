#!/usr/bin/env bash
set -Eeuo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
checkpoint="$project_dir/runs/act-105k-fresh-coloraug-chunk25-seed50-4060-run08/checkpoints/005000/pretrained_model"
output="$project_dir/runs/eval-act-chunk25-seed50-fixed20-h25-cuda4060-20261213"
test -s "$checkpoint/model.safetensors"; [[ ! -e "$output" ]] || { echo "Refusing existing output: $output" >&2; exit 2; }
used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"; [[ "$used" =~ ^[0-9]+$ ]] && ((used<2500)) || { echo "Refusing launch: ${used:-unknown} MiB" >&2; exit 75; }
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HOME="$project_dir/.cache/huggingface"; export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
export ACT_FIXED_RESET_CONFIG="$project_dir/configs/seed50-chunk25-fixed-unseen20-run08-20261213.json"
mkdir -p "$project_dir/logs"
timeout --signal=TERM --kill-after=15s 12m bash -c '
 set -euo pipefail
 setsid "$1/.venv/bin/python" "$1/src/eval_act_fixed_reset_task.py" --policy.type=act --policy.pretrained_path="$2" --policy.device=cuda --policy.chunk_size=25 --policy.n_action_steps=25 --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=20 --eval.use_async_envs=false --seed=2043 --output_dir="$3" --job_name=act_chunk25_seed50_fixed20_cuda4060 & child=$!
 trap "kill -TERM -- -$child 2>/dev/null||true;sleep 3;kill -KILL -- -$child 2>/dev/null||true" INT TERM
 while kill -0 "$child" 2>/dev/null; do used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits|tr -d "[:space:]" )"; if [[ ! "$used" =~ ^[0-9]+$ ]]||((used>=7000));then echo "4060 watchdog stopping only this eval at ${used:-unknown} MiB" >&2;kill -TERM -- -$child 2>/dev/null||true;sleep 3;kill -KILL -- -$child 2>/dev/null||true;wait "$child"||true;exit 76;fi;sleep 2;done
 wait "$child"
' _ "$project_dir" "$checkpoint" "$output" > "$project_dir/logs/eval-act-chunk25-seed50-fixed20-cuda4060-20261213.log" 2>&1
