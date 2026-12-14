# Reproduction

1. Use Python 3.12 and create a project-local virtual environment.
2. Install pinned packages from `requirements.txt`.
3. Keep the included Menagerie Go2 asset checkout at the pinned revision.
4. Run `python src/run_gait.py --run-dir results/<new-run-id> --duration 12 --sample-hz 50 --seed 7`.
5. Render `python src/render_media.py --run-dir results/<new-run-id> --media-dir media/<new-run-id>`.
6. Compare `metrics.json` and the trajectory CSV. Use a new run ID; do not overwrite previous runs.

The recorded reference experiment ran on the GMU workstation CPU, MuJoCo 3.17.0, Python 3.12 and a 2 ms physics timestep. Only lightweight source/model/results/media were synchronized to the local portfolio; the Python environment was not copied.
