#!/usr/bin/env bash
# Run the eight-episode pretrained PushT evaluation in a new directory.
set -euo pipefail
if [[ $# -ne 2 || -e "$2" ]]; then
    echo "Usage: $0 PINNED_MODEL_SNAPSHOT NEW_OUTPUT_DIR" >&2
    exit 2
fi
export SDL_VIDEODRIVER=dummy
export WANDB_MODE=disabled
lerobot-eval --policy.path="$1" --policy.device=cuda --env.type=pusht \
    --eval.batch_size=4 --eval.n_episodes=8 --seed=1000 --output_dir="$2"
