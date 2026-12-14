#!/usr/bin/env bash
set -Eeuo pipefail
p="$(cd "$(dirname "$0")/.."&&pwd)"
ck49="$p/runs/act-105k-fresh-coloraug-seed49-4060-run06/checkpoints/005000/pretrained_model"
ck51="$p/runs/act-105k-fresh-coloraug-seed51-4060-run09/checkpoints/005000/pretrained_model"
ck53="$p/runs/act-105k-fresh-coloraug-seed53-4060-20261214/checkpoints/005000/pretrained_model"
for ck in "$ck49" "$ck51" "$ck53"; do [[ -s "$ck/model.safetensors" ]] || { echo "Missing checkpoint: $ck" >&2; exit 2; }; done
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
export HF_HOME="$p/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
seeds=(20261219 20261220 20261221 20261222 20261223)
for pair in seed49 seed51 seed53; do
  case "$pair" in seed49) ck="$ck49";; seed51) ck="$ck51";; seed53) ck="$ck53";; esac
  for seed in "${seeds[@]}"; do
    run="eval-act-${pair}-unseen-random-${seed}-5ep-h25-cpu-20261214"; out="$p/runs/$run"; log="$p/logs/$run.log"
    if [[ -e "$out/eval_info.json" ]]; then echo "Already completed, preserving: $out"; continue; fi
    if [[ -e "$out" ]]; then echo "Existing incomplete output retained, skipping: $out" >&2; continue; fi
    echo "Starting CPU evaluation model=$pair seed=$seed episodes=5 horizon=25"
    set +e
    timeout --signal=TERM --kill-after=20s 20m "$p/.venv/bin/lerobot-eval" \
      --policy.type=act --policy.pretrained_path="$ck" --policy.device=cpu --policy.n_action_steps=25 \
      --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=5 \
      --eval.use_async_envs=false --seed="$seed" --output_dir="$out" --job_name="${pair}_unseen_${seed}_h25_cpu" > "$log" 2>&1
    rc=$?
    set -e
    echo "Finished model=$pair seed=$seed rc=$rc metrics=$([[ -s "$out/eval_info.json" ]] && echo present || echo missing)"
    if [[ ! -s "$out/eval_info.json" ]]; then echo "No metrics; stop to avoid corrupt comparisons" >&2; exit 3; fi
done
done
