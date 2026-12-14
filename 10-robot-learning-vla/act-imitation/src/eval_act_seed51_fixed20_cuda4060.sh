#!/usr/bin/env bash
set -Eeuo pipefail
p="$(cd "$(dirname "$0")/.." && pwd)";ck="$p/runs/act-105k-fresh-coloraug-seed51-4060-run09/checkpoints/005000/pretrained_model";out="$p/runs/eval-act-seed51-fixed20-h25-cuda4060-20261213"
test -s "$ck/model.safetensors";[[ ! -e "$out" ]]||{ echo "Refusing existing output" >&2;exit 2; }
used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits|tr -d '[:space:]')";[[ "$used" =~ ^[0-9]+$ ]]&&((used<2500))||{ echo "Refusing launch at ${used:-unknown} MiB" >&2;exit 75; }
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HOME="$p/.cache/huggingface";export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" SDL_VIDEODRIVER=dummy WANDB_MODE=disabled ACT_FIXED_RESET_CONFIG="$p/configs/seed51-fixed-unseen20-20261213.json"
timeout --signal=TERM --kill-after=15s 12m bash -c '
 set -euo pipefail;setsid "$1/.venv/bin/python" "$1/src/eval_act_fixed_reset_task.py" --policy.type=act --policy.pretrained_path="$2" --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=25 --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=20 --eval.use_async_envs=false --seed=2043 --output_dir="$3" --job_name=act_seed51_fixed20_h25_cuda4060 & child=$!
 trap "kill -TERM -- -$child 2>/dev/null||true;sleep 3;kill -KILL -- -$child 2>/dev/null||true" INT TERM
 while kill -0 "$child" 2>/dev/null;do u="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits|tr -d "[:space:]")";if [[ ! "$u" =~ ^[0-9]+$ ]]||((u>=7000));then echo "Watchdog stopping only seed51 eval at $u MiB";kill -TERM -- -$child 2>/dev/null||true;sleep 3;kill -KILL -- -$child 2>/dev/null||true;wait "$child"||true;exit 76;fi;sleep 2;done;wait "$child"
' _ "$p" "$ck" "$out" > "$p/logs/eval-act-seed51-fixed20-h25-cuda4060-20261213.log" 2>&1
