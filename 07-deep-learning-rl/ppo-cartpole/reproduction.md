# Reproduction

Run from a scratch copy of the portfolio root with the project layout and shared `tooling/` directory intact. The entry point writes to its own project tree. Use an isolated Python environment and install [the recorded dependencies](requirements.txt). GStreamer with x264 and the installed system fonts are required for generated demos.

The command trains a new policy in the scratch copy. To regenerate the recorded replay instead, copy the saved rollout NPZ and metrics into the scratch copy and add `--media-only`.

```bash
PYTHONPATH=tooling python 07-deep-learning-rl/ppo-cartpole/src/run.py
```

Compare against the [original metrics](metrics.json) and [raw result](results/evaluation.json).
