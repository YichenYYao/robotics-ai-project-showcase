# Reproduction

## Environment

- GMU workstation, Python 3.12.16, Linux x86_64.
- Project-local `.venv`, CPU PyTorch 2.15.0+cpu, four CPU threads.
- PyTorch is installed from the official CPU wheel index; remaining pins are in `requirements.txt`.
- CIFAR-10 Python archive is downloaded from the configured mirror and checked against the official MD5 `c58f30108f718f92721af3b95e74349a`.

## Run

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
.venv/bin/python src/train.py --run-dir runs/cnn-new
```

The run directory must not exist. The script downloads the dataset only if the extracted directory is absent. Current source includes a bounded range downloader (`src/download_dataset.py`) with official MD5 verification. The historical `cnn-03` run completed training but the original metrics-export step raised a scope error after checkpoint and confusion-matrix saves. `src/evaluate.py` and `src/finalize_metrics.py` recover the metadata and independently recompute held-out predictions without retraining. This recovery is preserved in the run logs and `recovery_note` field.

## Media

Run `python src/render_media.py` after `runs/cnn-03/metrics/metrics.json` exists. The PNG charts and panels use the saved training log and test confusion matrix. The MP4 is a 18-second H.264 static replay of six panels.
