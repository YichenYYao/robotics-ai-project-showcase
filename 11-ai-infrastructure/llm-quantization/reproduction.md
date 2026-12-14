# Reproduction

Run from a scratch copy of the portfolio root with the project layout and shared `tooling/` directory intact. The entry point writes to its own project tree. Use an isolated Python environment and install [the recorded dependencies](requirements.txt). GStreamer with x264 and the installed system fonts are required for generated demos.

Cache the pinned Qwen model and run on an x86 CPU with PyTorch x86 dynamic quantization support.

```bash
PYTHONPATH=tooling python 11-ai-infrastructure/llm-quantization/src/run.py
```

Compare against the [original metrics](metrics.json) and [raw result](results/benchmark.json).
