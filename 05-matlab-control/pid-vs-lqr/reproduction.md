# Reproduction

Run from a scratch copy of the portfolio root with the project layout and shared `tooling/` directory intact. The entry point writes to its own project tree. Use an isolated Python environment and install [the recorded dependencies](requirements.txt). GStreamer with x264 and the installed system fonts are required for generated demos.

The script integrates the configured plant with SciPy and uses GStreamer for video.

```bash
PYTHONPATH=tooling python 05-matlab-control/pid-vs-lqr/src/run.py
```

Compare against the [original metrics](metrics.json) and [raw result](results/response.csv).
