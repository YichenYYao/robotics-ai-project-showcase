# Reproduction

Execution was performed on the GMU workstation CPU, Python 3.12.3, using the isolated `.venv`. The model is CPU-only and starts from random weights.

1. Use Python 3.12 and create a fresh project venv.
2. Install CPU PyTorch 2.10.0 from `https://download.pytorch.org/whl/cpu`, then install NumPy and Matplotlib from `requirements.txt`.
3. Place the source corpus at `data/input.txt`; compare its SHA-256 to `sources.md`.
4. Run `OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 .venv/bin/python -u src/train.py`.
5. Read `runs/transformer-cpu-02/summary.json`, `metrics.jsonl`, and `generated.txt`. The script saves `model.pt` and attention matrices. It refuses to overwrite an existing run folder; set `RUN_ID=transformer-cpu-03` for a new run.

The run uses an 800-step budget, 90/10 chronological train/validation split, seed 1337, context length 128, batch size 32, four attention heads, two Transformer blocks, and AdamW learning rate 3e-4. No GPU is required.
