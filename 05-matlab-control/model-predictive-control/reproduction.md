# Reproduction

1. Create an isolated Python 3.12 environment and install `requirements.txt`.
2. From the project directory, run:

```bash
python src/run.py --out results/run-001
```

The runner requires a new output directory and refuses to overwrite existing run data. Use a new directory name for every run.

3. The selected output directory contains `trajectory.csv` with all control steps and `metrics.json` with measured summary values.
4. Run `python src/render_media.py` to regenerate charts and the telemetry-driven 22-second visualization from the CSV. The MP4 is not a screen recording from MATLAB or Simulink.
