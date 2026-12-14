# Reproduction

## Environment

Python 3.12.16 with NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2 and Pillow 13.0.0. FFmpeg 6.1.1 was already available on the workstation. The run used CPU only.

## Create a project environment

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Run a fresh simulation

```bash
.venv/bin/python src/simulate_2r.py \
  --output results/run-04 \
  --media media/run-04 \
  --duration 15 --rate 100
.venv/bin/python src/export_web_data.py --run run-04
```

The simulation script refuses to reuse an existing results directory. Pass the new run ID to `export_web_data.py`; it creates the two JSON files in that run folder with exclusive create mode, so it refuses to overwrite existing files.

## Verify

Confirm that the trajectory has 1,501 rows at 0.01 s intervals, both torque traces remain within ±8 N·m, the 4.5–4.7 s disturbance is recorded, and the final pose error agrees with `metrics.json`. The video is H.264 at 1920×1080, 30 fps, and 16.7 seconds; it is rendered from sampled simulation states.
