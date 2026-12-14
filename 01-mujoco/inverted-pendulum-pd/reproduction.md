# Reproduction

1. Create and activate a project-level Python 3.12 environment. Install `requirements.txt`.
2. Run the three initial conditions into fresh directories:

```bash
python src/run.py --model configs/pendulum.xml --out results/run-015 --initial-angle 0.15
python src/run.py --model configs/pendulum.xml --out results/run-028 --initial-angle 0.28
python src/run.py --model configs/pendulum.xml --out results/run-040 --initial-angle 0.40
```

3. Each output directory contains `response.csv` and measured `metrics.json`. Never reuse a nonempty output directory.
4. Run `python src/render_media.py` after the primary CSV is present to produce charts and the visualized telemetry replay. The delivered MP4 shows the measured MuJoCo trajectory in a custom visualization, not a native GUI capture.
