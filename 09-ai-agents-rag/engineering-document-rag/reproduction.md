# Reproduction

Run from a scratch copy of the portfolio root with the project layout and shared `tooling/` directory intact. The entry point writes to its own project tree. Use an isolated Python environment and install [the recorded dependencies](requirements.txt). GStreamer with x264 and the installed system fonts are required for generated demos.

Copy the bundled corpus into the scratch copy and cache the pinned Qwen model first.

```bash
PYTHONPATH=tooling python 09-ai-agents-rag/engineering-document-rag/src/run.py
```

Compare against the [original metrics](metrics.json) and [raw result](results/trace.json).

## Source-grounded CLI

Install the listed dependencies in an isolated CUDA-capable environment and cache the MiniLM checkpoint. To reproduce the source-bound result used for display:

```bash
python src/query.py "Which file defines the inertial parameters?"
```

To repeat the 15-case evaluation, create a new run directory, copy the [workstation evaluator](runs/gmu-reranker-v6/src/run.py) under its `src/` folder and link the project corpus as its `corpus/`. Cache the Qwen model revision specified in the evaluator. The evaluator records grounded excerpts and free-form model output separately.
