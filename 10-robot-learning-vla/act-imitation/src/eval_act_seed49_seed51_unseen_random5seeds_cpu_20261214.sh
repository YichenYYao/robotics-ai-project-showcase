#!/usr/bin/env bash
set -Eeuo pipefail
p="$(cd "$(dirname "$0")/.."&&pwd)"
ck49="$p/runs/act-105k-fresh-coloraug-seed49-4060-run06/checkpoints/005000/pretrained_model"
ck51="$p/runs/act-105k-fresh-coloraug-seed51-4060-run09/checkpoints/005000/pretrained_model"
[[ -s "$ck49/model.safetensors" && -s "$ck51/model.safetensors" ]]
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
export HF_HOME="$p/.cache/huggingface"; export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
seeds=(20261214 20261215 20261216 20261217 20261218)
for pair in seed49 seed51; do
  if [[ "$pair" == seed49 ]]; then ck="$ck49"; else ck="$ck51"; fi
  for seed in "${seeds[@]}"; do
    run="eval-act-${pair}-unseen-random-${seed}-5ep-h25-cpu-20261214"; out="$p/runs/$run"; log="$p/logs/$run.log"
    [[ ! -e "$out" ]] || { echo "Refusing existing output: $out" >&2; exit 2; }
    echo "Starting CPU evaluation model=$pair seed=$seed episodes=5 horizon=25"
    timeout --signal=TERM --kill-after=20s 20m "$p/.venv/bin/lerobot-eval" \
      --policy.type=act --policy.pretrained_path="$ck" --policy.device=cpu --policy.n_action_steps=25 \
      --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=5 \
      --eval.use_async_envs=false --seed="$seed" --output_dir="$out" --job_name="${pair}_unseen_${seed}_h25_cpu" > "$log" 2>&1
done
done
