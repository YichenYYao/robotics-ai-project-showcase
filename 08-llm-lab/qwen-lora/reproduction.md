# Reproduction

Run from a scratch copy of the portfolio root with the project layout and shared `tooling/` directory intact. The entry point writes to its own project tree. Use an isolated Python environment and install [the recorded dependencies](requirements.txt). GStreamer with x264 and the installed system fonts are required for generated demos.

Cache the pinned Qwen model in the Hugging Face cache before running the offline experiment.

```bash
PYTHONPATH=tooling python 08-llm-lab/qwen-lora/src/run.py
```

Compare against the [original metrics](metrics.json) and [raw result](results/experiment.json).
