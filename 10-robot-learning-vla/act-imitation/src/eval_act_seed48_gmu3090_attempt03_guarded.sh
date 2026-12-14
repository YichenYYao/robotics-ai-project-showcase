#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
gpu_state() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'NR==2 {gpu=$1} {sum+=$1} END {if (gpu=="") exit 2; print gpu, sum}'; }
run_eval() {
 local label="$1" checkpoint="$2" config="$3" output="$4" logfile="$5"
 [[ -s "$checkpoint/model.safetensors" ]]
 [[ ! -e "$output" ]] || { echo "Refusing existing output: $output" >&2; return 2; }
 local state gpu_used total_used rc=0
 state="$(gpu_state)" || return 76; read -r gpu_used total_used <<< "$state"
 if (( gpu_used >= 2500 || total_used >= 30000 )); then echo "Refusing $label eval: RTX3090=${gpu_used} MiB combined=${total_used} MiB" >&2; return 75; fi
 export CUDA_VISIBLE_DEVICES=1 HF_HOME="$project_dir/.cache/huggingface"
 export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
 export ACT_FIXED_RESET_CONFIG="$project_dir/$config"
 setsid timeout --signal=TERM --kill-after=15s 15m "$project_dir/.venv/bin/python" "$project_dir/src/eval_act_fixed_reset_task_seed48.py" \
  --policy.type=act --policy.pretrained_path="$checkpoint" --policy.device=cuda --policy.n_action_steps=25 \
  --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=20 --eval.use_async_envs=false \
  --seed=2043 --output_dir="$output" --job_name="$label" > "$project_dir/logs/$logfile" 2>&1 &
 local child=$!
 while kill -0 "$child" 2>/dev/null; do
  if ! state="$(gpu_state)"; then echo "Cannot read GPU memory; stopping own eval." >&2; kill -TERM -- "-$child" 2>/dev/null || true; rc=76; break; fi
  read -r gpu_used total_used <<< "$state"
  if (( gpu_used >= 20000 || total_used >= 30000 )); then echo "GPU watchdog stopping own eval: RTX3090=${gpu_used} MiB combined=${total_used} MiB" >&2; kill -TERM -- "-$child" 2>/dev/null || true; sleep 4; kill -KILL -- "-$child" 2>/dev/null || true; rc=76; break; fi
  sleep 2
 done
 if wait "$child"; then :; else local child_rc=$?; (( rc != 0 )) || rc=$child_rc; fi
 printf '%s\n' "$rc" > "$project_dir/logs/$logfile.exit"
 return "$rc"
}
run_eval seed48 "$project_dir/runs/act-105k-train80pct-seed48-gmu3090-guarded-06/checkpoints/005000/pretrained_model" configs/seed48-train80-fixed-unseen20-20261213.json "$project_dir/runs/eval-act-seed48-train80-fixed-unseen20-h25-gmu3090-attempt03" eval-act-seed48-train80-attempt03.log
run_eval base100k "$project_dir/runs/act-100k-cpu-resume-01/checkpoints/100000/pretrained_model" configs/base100k-fixed-unseen20-gmu3090-20261213.json "$project_dir/runs/eval-act-base100k-fixed-unseen20-h25-gmu3090-attempt03" eval-act-base100k-attempt03.log
