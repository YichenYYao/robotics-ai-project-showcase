#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "$0")/.." && pwd)"
gpu_state() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk 'NR==2 {gpu=$1} {sum+=$1} END {if (gpu=="") exit 2; print gpu, sum}'; }
run_eval() {
  local label="$1" checkpoint="$2" config="$3" output="$4" logfile="$5"
  [[ ! -e "$output" ]] || { echo "Refusing existing output: $output" >&2; return 2; }
  local gpu_used total_used
  read -r gpu_used total_used < <(gpu_state)
  if (( gpu_used >= 2500 || total_used >= 30000 )); then echo "Refusing $label evaluation: RTX3090=${gpu_used} MiB combined=${total_used} MiB" >&2; return 75; fi
  export ACT_FIXED_RESET_CONFIG="$project_dir/$config"
  set +e
  timeout --signal=TERM --kill-after=15s 15m bash -c '
    set -euo pipefail
    setsid "$1/.venv/bin/python" "$1/src/eval_act_fixed_reset_task_seed48.py" --policy.type=act --policy.pretrained_path="$2" --policy.device=cuda --policy.n_action_steps=25 --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=20 --eval.use_async_envs=false --seed=2043 --output_dir="$3" --job_name="$4" &
    child=$!; trap "kill -TERM -- -$child 2>/dev/null || true; sleep 3; kill -KILL -- -$child 2>/dev/null || true" INT TERM
    while kill -0 "$child" 2>/dev/null; do
      read -r gpu_used total_used < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '\''NR==2 {gpu=$1} {sum+=$1} END {if (gpu=="") exit 2; print gpu, sum}'\'') || { echo "Cannot read GPU memory; stopping own evaluation." >&2; kill -TERM -- -$child 2>/dev/null || true; wait "$child" || true; exit 76; }
      if (( gpu_used >= 20000 || total_used >= 30000 )); then echo "GPU watchdog stopping own evaluation: RTX3090=${gpu_used} MiB combined=${total_used} MiB" >&2; kill -TERM -- -$child 2>/dev/null || true; sleep 5; kill -KILL -- -$child 2>/dev/null || true; wait "$child" || true; exit 76; fi
      sleep 2
    done
    wait "$child"
  ' _ "$project_dir" "$checkpoint" "$output" "$label" > "$project_dir/logs/$logfile" 2>&1
  local rc=$?; printf '%s\n' "$rc" > "$project_dir/logs/$logfile.exit"; set -e; return "$rc"
}
run_eval seed48 "$project_dir/runs/act-105k-train80pct-seed48-gmu3090-guarded-06/checkpoints/005000/pretrained_model" configs/seed48-train80-fixed-unseen20-20261213.json "$project_dir/runs/eval-act-seed48-train80-fixed-unseen20-h25-gmu3090" eval-act-seed48-train80-fixed-unseen20-gmu3090.log
run_eval base100k "$project_dir/runs/act-100k-cpu-resume-01/checkpoints/100000/pretrained_model" configs/base100k-fixed-unseen20-gmu3090-20261213.json "$project_dir/runs/eval-act-base100k-fixed-unseen20-h25-gmu3090" eval-act-base100k-fixed-unseen20-gmu3090.log
