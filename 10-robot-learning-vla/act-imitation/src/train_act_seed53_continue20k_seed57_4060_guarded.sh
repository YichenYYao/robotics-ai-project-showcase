#!/usr/bin/env bash
set -Eeuo pipefail
p="$(cd "$(dirname "$0")/.."&&pwd)"
run="$p/runs/act-125k-fresh-lowlr-seed57-4060-20261214"
cfg="$p/configs/train-20k-continued-seed53-lr2e6-seed57-4060-20261214.json"
log="$p/logs/train-act-seed53-continue20k-seed57-4060-20261214.log"
ck="$p/runs/act-105k-fresh-coloraug-seed53-4060-20261214/checkpoints/005000/pretrained_model"
[[ ! -e "$run" ]]||{ echo "Refusing existing output: $run" >&2;exit 2; }
[[ -s "$cfg" && -s "$ck/model.safetensors" ]]||{ echo "Missing config or seed53 checkpoint" >&2;exit 2; }
used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits|tr -d '[:space:]')"
[[ "$used" =~ ^[0-9]+$ ]]&&((used<1000))||{ echo "RTX4060 busy: $used MiB" >&2;exit 75; }
export CUDA_VISIBLE_DEVICES=0 HF_HOME="$p/.cache/huggingface" WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
cd "$p"
setsid timeout --signal=TERM --kill-after=20s 30m "$p/.venv/bin/lerobot-train" --config_path="$cfg" --resume=false --output_dir="$run" --job_name=act_pusht_20k_continue_from_seed53_lr2e6_seed57_4060 --steps=20000 --save_freq=2500 --batch_size=2 --seed=57 --policy.device=cuda:0 --policy.pretrained_path="$ck" --optimizer.lr=2e-6 --scheduler.type=diffuser --scheduler.name=constant --scheduler.num_warmup_steps=0 --use_policy_training_preset=false --policy.optimizer_lr=2e-6 --policy.optimizer_lr_backbone=2e-6 --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=3 --dataset.image_transforms.random_order=false --policy.push_to_hub=false --wandb.enable=false > "$log" 2>&1 &
pid=$!
rc=0
last=-1
last_change=$SECONDS
while kill -0 "$pid" 2>/dev/null; do
  used="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits|tr -d '[:space:]')"||used=99999
  size="$(stat -c%s "$log" 2>/dev/null||echo 0)"
  if [[ "$size" != "$last" ]]; then last=$size;last_change=$SECONDS;fi
  if [[ ! "$used" =~ ^[0-9]+$ ]]||((used>=7500)); then
    echo "RTX4060 watchdog stopping only ACT seed57 at $used MiB" >> "$log"
    kill -TERM -- "-$pid" 2>/dev/null||true;sleep 5;kill -KILL -- "-$pid" 2>/dev/null||true;rc=76;break
  elif ((SECONDS-last_change>600)); then
    echo "ACT seed57 output stalled >600s; stopping only this run" >> "$log"
    kill -TERM -- "-$pid" 2>/dev/null||true;sleep 5;kill -KILL -- "-$pid" 2>/dev/null||true;rc=77;break
  fi
  sleep 2
done
if wait "$pid"; then :; else c=$?;((rc!=0))||rc=$c;fi
printf '\nexit_code=%s\n' "$rc" >> "$log"
exit "$rc"
