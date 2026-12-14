#!/usr/bin/env bash
set -Eeuo pipefail
p="$(cd "$(dirname "$0")/.."&&pwd)"
ck="$p/runs/act-125k-fresh-lowlr-seed57-4060-20261214/checkpoints/020000/pretrained_model"
[[ -s "$ck/model.safetensors" ]] || { echo "Missing completed seed57 checkpoint: $ck" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
export HF_HOME="$p/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
for seed in 20261219 20261220 20261221 20261222 20261223; do
  run="eval-act-seed57-unseen-random-${seed}-5ep-h25-cpu-20261214"; out="$p/runs/$run"; log="$p/logs/$run.log"
  if [[ -s "$out/eval_info.json" ]]; then echo "Already completed, preserving: $out"; continue; fi
  if [[ -e "$out" ]]; then echo "Existing incomplete output retained, refusing overwrite: $out" >&2; exit 3; fi
  echo "Evaluating ACT seed57 on held-out seed $seed (5 episodes, horizon 25)"
  timeout --signal=TERM --kill-after=20s 20m "$p/.venv/bin/lerobot-eval" \
    --policy.type=act --policy.pretrained_path="$ck" --policy.device=cpu --policy.n_action_steps=25 \
    --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=5 \
    --eval.use_async_envs=false --seed="$seed" --output_dir="$out" --job_name="act_seed57_unseen_${seed}_h25_cpu" > "$log" 2>&1
  [[ -s "$out/eval_info.json" ]] || { echo "Missing metrics for seed $seed; stopping before corrupting comparison." >&2; exit 4; }
done
