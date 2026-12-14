# Reproduction

## Environment

- Python 3.12.3
- PyTorch 2.15.0+cpu and NumPy 2.5.5 in the project virtual environment
- Matplotlib 3.6.3 and Pillow 10.2.0 from the workstation’s system Python for figures
- GStreamer 1.24.2 with `x264enc` and `mp4mux` for H.264 encoding
- CPU only; the project environment reports `torch.cuda.is_available() == False`

## Steps

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p data
if [ ! -f data/tinyshakespeare.txt ]; then
  curl -L --fail https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt
fi
test ! -e results/reproduce-01
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 .venv/bin/python src/train_gpt.py \
  --data data/tinyshakespeare.txt --config configs/training.json \
  --output results/reproduce-01 | tee logs/reproduce-01.log
```

The published run is `results/run-02`. `logs/run-01.log` records an initial dependency check that stopped before training because NumPy was missing. `logs/run-02.log` records the 800-update training run and its post-training export exception. The checkpoint, loss CSV, generated samples, and dataset/tokenizer metadata were saved before that exception; `src/recover_artifacts.py` then calculated the full held-out loss and attention tensor from the preserved checkpoint. The corrected training source now detaches the attention tensor before NumPy export.

To regenerate visuals, use the system Python that has Matplotlib, Pillow, GObject introspection, and GStreamer installed:

```bash
python3 src/render_assets.py
```

The script creates 1920×1080 screenshots, WebP versions, thumbnails, plots, and a 17.5-second H.264 result reel. The video displays seven real checkpoint-derived visualizations, each held for 2.5 seconds; it is a time-compressed media summary, not a live recording of optimization.

## Validation

Recompute the run metrics from `results/run-02/training.csv`, `results/run-02/metrics.json`, `results/run-02/attention-sample.npy`, and `results/run-02/generations.json`. The checkpoint contains model weights and configuration; it is not included in the website handoff.
