#!/usr/bin/env bash
set -Eeuo pipefail
p="$(cd "$(dirname "$0")/.."&&pwd)";base="$p/runs/act-105k-fresh-coloraug-seed53-4060-20261214/checkpoints/005000/pretrained_model";candidate="$p/runs/act-105k-fresh-coloraug-seed58-4060-20261214/checkpoints/005000/pretrained_model";fixed="$p/configs/base100k-fixed-unseen20-20261213.json";log="$p/logs/eval-act-seed53-seed58-fixed20-h25-cuda4060-20261214.log"
[[ -s "$base/model.safetensors" && -s "$candidate/model.safetensors" && -s "$fixed" ]]||{ echo 'Missing checkpoint or fixed-state config' >&2;exit 2; }
for name in seed53 seed58;do out="$p/runs/eval-act-$name-fixed20-h25-cuda4060-20261214";[[ ! -e "$out" ]]||{ echo "Refusing existing run: $out" >&2;exit 2; };done
used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits|tr -d '[:space:]')";[[ "$used" =~ ^[0-9]+$ ]]&&((used<1000))||{ echo "RTX4060 busy: $used MiB" >&2;exit 75; }
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false SDL_VIDEODRIVER=dummy WANDB_MODE=disabled HF_HOME="$p/.cache/huggingface";export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" ACT_FIXED_RESET_CONFIG="$fixed";cd "$p"
for name in seed53 seed58;do if [[ "$name" == seed53 ]];then ck="$base";else ck="$candidate";fi;out="$p/runs/eval-act-$name-fixed20-h25-cuda4060-20261214";mkdir -p "$out";echo "START $name $(date -Is)" >> "$log"
timeout --signal=TERM --kill-after=20s 12m bash -c '
 set -euo pipefail; setsid "$1/.venv/bin/python" "$1/src/eval_act_fixed_reset_task.py" --policy.type=act --policy.pretrained_path="$2" --policy.device=cuda --policy.n_action_steps=25 --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=20 --eval.use_async_envs=false --seed=2043 --output_dir="$3" --job_name="act_${4}_fixed20_h25_cuda4060" & child=$!; last=-1;changed=$SECONDS
 while kill -0 "$child" 2>/dev/null;do used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits|tr -d "[:space:]")";sz=$(stat -c%s "$5" 2>/dev/null||echo 0);if [[ "$sz" != "$last" ]];then last=$sz;changed=$SECONDS;fi;if [[ ! "$used" =~ ^[0-9]+$ ]]||((used>=7500))||((SECONDS-changed>300));then echo "Watchdog stop $4 GPU=$used logstall=$((SECONDS-changed))" >> "$5";kill -TERM -- "-$child" 2>/dev/null||true;sleep 3;kill -KILL -- "-$child" 2>/dev/null||true;wait "$child"||true;exit 76;fi;sleep 2;done;wait "$child"
' _ "$p" "$ck" "$out" "$name" "$log" >> "$log" 2>&1
test -s "$out/eval_info.json";grep -q 'VERIFIED_ACT_FIXED_RESET call=39' "$log";echo "COMPLETE $name $(date -Is)" >> "$log";done
