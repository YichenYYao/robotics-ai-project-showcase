# ARCHIVED FAILED ATTEMPT: LeRobot 0.4.4 PushTEnvConfig rejects --env.video and --env.video_interval. No evaluation output was created; use the successful 20-episode run and its recorded first 10 videos instead.
#!/usr/bin/env bash
set -Eeuo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
checkpoint="$project_dir/runs/act-110k-explicit-lr2e6-coloraug-3090-02/checkpoints/005000/pretrained_model"
test -s "$checkpoint/model.safetensors"
export ACT_FIXED_RESET_CONFIG="$project_dir/configs/action-horizon-fixed-unseen20-recordall-20261213.json"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HOME="$project_dir/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
run="eval-act-110k-fixedreset-horizon25-unseen20-recordall"
output="$project_dir/runs/$run"
[[ ! -e "$output" ]] || { echo "Refusing existing run: $output" >&2; exit 2; }
mkdir -p "$project_dir/logs"
timeout --signal=TERM --kill-after=30s 15m "$project_dir/.venv/bin/python" "$project_dir/src/eval_act_fixed_reset_task.py" \
  --policy.type=act --policy.pretrained_path="$checkpoint" --policy.device=cpu --policy.n_action_steps=25 \
  --env.type=pusht --env.task=PushT-v0 --env.video=true --env.video_interval=1 \
  --eval.batch_size=1 --eval.n_episodes=20 --eval.use_async_envs=false --seed=2043 \
  --output_dir="$output" --job_name=act_unseen_fixedreset_h25_recordall_cpu \
  >"$project_dir/logs/$run.log" 2>&1
