# Reproduction

Run from a scratch copy of the portfolio root with the project layout and shared `tooling/` directory intact. The entry point writes to its own project tree. Use an isolated Python environment and install [the recorded dependencies](requirements.txt). GStreamer with x264 and the installed system fonts are required for generated demos.

Place the pinned Menagerie `franka_emika_panda` asset directory in the scratch root under `.cache/`. Configure a working MuJoCo offscreen backend and the source's system fonts.

```bash
PYTHONPATH=tooling python 01-mujoco/franka-panda-ik/src/run.py
```

Compare against the [original metrics](metrics.json) and [raw result](results/trajectory.csv).
