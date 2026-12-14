#!/usr/bin/env bash
set -Eeuo pipefail
p="$(cd "$(dirname "$0")/.."&&pwd)"
ck="$p/runs/act-105k-fresh-coloraug-seed51-4060-run09/checkpoints/005000/pretrained_model"
[[ -s "$ck/model.safetensors" ]]
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
export HF_HOME="$p/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
for seed in 20261214 20261215 20261216 20261217 20261218; do
  run="eval-act-seed51-unseen-random-${seed}-5ep-h100-cpu-20261214"; out="$p/runs/$run"; log="$p/logs/$run.log"
  [[ ! -e "$out" ]] || { echo "Refusing existing output: $out" >&2; exit 2; }
  echo "Starting CPU evaluation model=seed51 seed=$seed episodes=5 horizon=100"
  timeout --signal=TERM --kill-after=20s 20m "$p/.venv/bin/lerobot-eval" \
    --policy.type=act --policy.pretrained_path="$ck" --policy.device=cpu --policy.n_action_steps=100 \
    --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=5 \
    --eval.use_async_envs=false --seed="$seed" --output_dir="$out" --job_name="seed51_unseen_${seed}_h100_cpu" > "$log" 2>&1
done
