# Reproduction

1. Use Python 3.12 and install `requirements.txt` for local analysis.
2. Run `python src/analyze_public_episode.py` from this project directory. It reads the committed compact CSV and source images and creates the five portfolio views plus metrics.
3. Optional source re-export requires LeRobot 0.4.4 and a local cache of `lerobot/pusht` v3.0 at commit `b1c3ecbae7f244acc039a3dbc255a00dad1372b9`. Run `python src/export_sample_episode.py --dataset-root /path/to/lerobot-pusht --output results/new-episode-export`.
4. The MP4 is an H.264 montage of five evidence cards at 30 fps; it is not a simulator recording and is not time-compressed.

No model weights or GPU are required for the included analysis. The workstation replication log and its outputs are preserved in `runs/gmu-cpu-analysis-01/`; it parses the same episode and is not an independent sample.
