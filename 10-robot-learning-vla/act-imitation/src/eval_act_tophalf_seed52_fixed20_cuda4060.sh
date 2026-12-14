#!/usr/bin/env bash
set -Eeuo pipefail
p="$(cd "$(dirname "$0")/.."&&pwd)";ck="$p/runs/act-105k-top-half-coloraug-seed52-4060-20261214/checkpoints/005000/pretrained_model";out="$p/runs/eval-act-top-half-seed52-fixed20-h25-cuda4060-20261214";log="$p/logs/eval-act-top-half-seed52-fixed20-h25-cuda4060-20261214.log";resetcfg="$p/configs/seed51-fixed-unseen20-20261213.json"
[[ -s "$ck/model.safetensors" ]]||{ echo 'Missing checkpoint' >&2;exit 2; };[[ ! -e "$out" ]]||{ echo 'Refusing existing output' >&2;exit 2; }
used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits|tr -d '[:space:]')";[[ "$used" =~ ^[0-9]+$ ]]&&((used<1000))||{ echo "Refusing launch at ${used:-unknown} MiB" >&2;exit 75; }
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false;export HF_HOME="$p/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" SDL_VIDEODRIVER=dummy WANDB_MODE=disabled ACT_FIXED_RESET_CONFIG="$resetcfg"
setsid timeout --signal=TERM --kill-after=15s 20m "$p/.venv/bin/python" "$p/src/eval_act_fixed_reset_task.py" --policy.type=act --policy.pretrained_path="$ck" --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=25 --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=20 --eval.use_async_envs=false --seed=2043 --output_dir="$out" --job_name=act_tophalf_seed52_fixed20_h25_cuda4060 > "$log" 2>&1 &pid=$!;rc=0
while kill -0 "$pid" 2>/dev/null;do used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits|tr -d '[:space:]')"||used=99999;if [[ ! "$used" =~ ^[0-9]+$ ]]||((used>=7500));then echo "RTX4060 watchdog stopping only seed52 eval at $used MiB" >> "$log";kill -TERM -- "-$pid" 2>/dev/null||true;sleep 5;kill -KILL -- "-$pid" 2>/dev/null||true;rc=76;break;fi;sleep 2;done
if wait "$pid";then :;else c=$?;((rc!=0))||rc=$c;fi;printf '\nexit_code=%s\n' "$rc" >> "$log";exit "$rc"
