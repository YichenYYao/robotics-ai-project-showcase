#!/usr/bin/env bash
set -Eeuo pipefail
p="$(cd "$(dirname "$0")/.." && pwd)"
base53="$p/runs/act-105k-fresh-coloraug-seed53-4060-20261214/checkpoints/005000/pretrained_model"
base57="$p/runs/act-125k-fresh-lowlr-seed57-4060-20261214/checkpoints/020000/pretrained_model"
root="$p/runs/eval-act-seed53-vs-seed57-unseen-seeds29-33-cpu-20261214"
[[ -s "$base53/model.safetensors" && -s "$base57/model.safetensors" ]] || { echo 'Missing checkpoint'; exit 2; }
[[ ! -e "$root" ]] || { echo "Refusing existing output $root"; exit 3; }
mkdir -p "$root" "$p/logs"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false SDL_VIDEODRIVER=dummy WANDB_MODE=disabled HF_HOME="$p/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
for model in seed53 seed57; do
  ck="$base53"; [[ "$model" == seed57 ]] && ck="$base57"
  for seed in 20261229 20261230 20261231 20261232 20261233; do
    available_kb="$(awk '/MemAvailable/ {print $2}' /proc/meminfo)"
    load1="$(awk '{print $1}' /proc/loadavg)"
    awk -v m="$available_kb" 'BEGIN{exit !(m >= 4500000)}' || { echo "CPU evaluation deferred: available memory ${available_kb}kB"; exit 75; }
    awk -v l="$load1" 'BEGIN{exit !(l < 12.0)}' || { echo "CPU evaluation deferred: load average $load1"; exit 76; }
    out="$root/$model/seed-$seed"; log="$p/logs/eval-act-$model-unseen-$seed-h25-cpu-20261214.log"
    [[ ! -e "$out" ]] || { echo "Refusing existing output $out"; exit 4; }
    mkdir -p "$out"
    cmd=("$p/.venv/bin/lerobot-eval" --policy.type=act --policy.pretrained_path="$ck" --policy.device=cpu --policy.n_action_steps=25 --env.type=pusht --env.task=PushT-v0 --eval.batch_size=1 --eval.n_episodes=5 --eval.use_async_envs=false --seed="$seed" --output_dir="$out" --job_name="${model}_unseen_${seed}_h25_cpu")
    setsid timeout --signal=TERM --kill-after=20s 5m "${cmd[@]}" > "$log" 2>&1 & pid=$!
    while kill -0 "$pid" 2>/dev/null; do
      available_kb="$(awk '/MemAvailable/ {print $2}' /proc/meminfo)"; load1="$(awk '{print $1}' /proc/loadavg)"
      if (( available_kb < 4000000 )) || awk -v l="$load1" 'BEGIN{exit !(l >= 14.0)}'; then
        echo "Watchdog stopping only ACT CPU evaluation PID $pid: MemAvailable=${available_kb}kB load1=$load1" >> "$log"
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
        sleep 3; kill -KILL -- "-$pid" 2>/dev/null || true
        exit 77
      fi
      sleep 2
    done
    wait "$pid"
    [[ -s "$out/eval_info.json" ]] || { echo "Missing eval_info: $out"; exit 5; }
    echo "complete $model seed=$seed"
  done
done
echo "All ten CPU evaluations completed: $root"
