# Reproduction

1. Use the preserved input at `../../03-isaac-sim-lab/synthetic-data/results/runs/gmu-04-pathtrace/dataset/`.
2. Use the Python 3.12 environment with Open3D 0.19.0 and the pinned dependencies in `requirements.txt`.
3. Run `python src/run_pose_pipeline.py --dataset ../../03-isaac-sim-lab/synthetic-data/results/runs/gmu-04-pathtrace/dataset --run-dir results/local-run-01`.
4. Inspect the generated `metrics.json`, `pose-estimates.csv`, and `pointclouds/frame_0001.ply`.
5. Run `python src/render_media.py --run-dir results/local-run-01` to regenerate the result panels, thumbnails, and chart.

The default output path must not already exist. The saved camera intrinsic estimate is calibrated from frame 0 only; evaluation uses frames 1–11. On the GMU workstation the source dataset is stored under `03-isaac-sim-lab/synthetic-data/runs/gmu-04-pathtrace/dataset`; the launcher detects that path and also supports the local `results/runs/...` mirror. Runs 01–04 are separate and retained. Run 03 repeats Run 02 because an intermediate source sync targeted the project root rather than `src/`; it is explicitly not treated as an independent algorithm result. Run 04 is the accepted implementation.
