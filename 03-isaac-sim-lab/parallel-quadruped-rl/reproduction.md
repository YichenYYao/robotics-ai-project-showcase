# Reproduction

## Required environment

- Ubuntu 24.04.5, Python 3.12.16
- NVIDIA Isaac Sim 6.2.0.0
- Isaac Lab 28.0.0, commit `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`
- Isaac Lab Tasks 25.2.0, RSL-RL 5.5.1, PyTorch 2.11.0+cu130
- Compatible NVIDIA GPU and the Isaac Lab Go2 asset available through its configured Nucleus path

## Training

From the Isaac Lab checkout, use a new experiment/run name and preserve the resulting logs:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/train.py \
  --rl_library rsl_rl \
  --task Isaac-Velocity-Flat-UnitreeGo2 \
  --num_envs 256 --max_iterations 500 \
  --experiment_name portfolio-parallel-quadruped-go2-20261205 \
  --run_name run-04 --device cuda:0 --visualizer none
```

The archived run resolved to 256 environments, 24 steps per environment per iteration, seed 42 and `cuda:0`. Its outputs are kept in `configs/`, `results/` and `logs/train-500.log`.

## Independent rollout

```bash
./isaaclab.sh -p /path/to/parallel-quadruped-rl/src/evaluate_policy.py \
  --checkpoint /path/to/model_499.pt \
  --output /path/to/new-eval-directory \
  --steps 120 --num_envs 1 --seed 421 --device cuda:0
```

Use a fresh output directory; the script refuses to overwrite one. For screenshots and a short native Kit capture, Isaac Lab's `play.py` supports `--video`; install MoviePy and imageio-ffmpeg in the project Isaac Lab virtual environment first. This project’s published MP4 was assembled from 120 one-frame Kit clips at 8 fps and is explicitly slowed to 6.25x below simulation rate.

## Verify

Compare `results/training-scalars.csv` against the preserved TensorBoard event file. Recompute the 120 CSV rows and confirm `dt_s=0.02`, the listed 12-joint order and WXYZ root quaternion in `runs/eval-01/metrics.json`. The original 120-step seed421 rollout and the upstream training success scalar alone do not establish walking. A separate low-speed seed44 training run was evaluated on held-out seeds503–506; 54/64 environments passed the declared criteria. The bounded project is accepted for low-speed flat-ground locomotion only. The native seed507 demo is a playback, not a further metric evaluation.
