# LeRobot PushT Public Dataset Replay

## Overview
This project inspects and visualizes one expert demonstration from the public `lerobot/pusht` dataset. The exported sample has 161 observation/action pairs at 10 Hz and ends with the dataset success flag set to `false`. It is a PushT simulator dataset replay, not a real robot collection or a learned policy rollout.

## Technical Objectives
- Read a version-pinned LeRobot episode and retain its source observations, state, actions, reward and terminal flags.
- Visualize state/action paths, time series and reward from the actual exported values.
- Make the dataset provenance and coordinate units explicit for future web use.

## Technology Stack and Architecture
The original episode was read with LeRobot 0.4.4 from dataset `lerobot/pusht`, revision `v3.0`, commit `b1c3ecbae7f244acc039a3dbc255a00dad1372b9`. The compact CSV, three source observation images and metadata are retained in `results/public-expert-episode-001/`. `src/analyze_public_episode.py` parses that sample on CPU and generates the figures and metrics. `src/export_sample_episode.py` documents how to export an episode from a local dataset cache.

## Algorithm Explanation
This is dataset replay and analysis, not model training. At each source timestamp, the observation includes a 2D agent point and the action is a 2D control point in PushT's native environment coordinate frame. The analysis calculates path length and reward summaries, then plots the source samples without resampling or changing their values.

## Implementation Details
- Input: `trajectory.csv`, source observation images and episode metadata.
- Output: 1920×1080 evidence cards, charts, WebP copies, thumbnails and structured `metrics.json`.
- The source values are preserved in native PushT pixel-like environment units; no conversion to meters or radians is performed.
- The final frame's terminal success flag is false. No joint state exists in this planar PushT sample.

## Experimental Setup and Results
One public episode contains 161 frames over 16.0 seconds at 10 Hz. Mean per-frame `next.reward` is 0.316857. The episode's terminal success flag is false. These values come directly from the included CSV and metadata.

## Limitations
Only one public simulation demonstration is analyzed. PushT is a planar pushing task and does not provide physical robot joints, a real camera, real teleoperation or hardware deployment. The generated video is a short montage of evidence cards, not a continuous simulator run; this is stated in the video and reproduction notes.

## Installation and Reproduction
Install the packages in `requirements.txt`. Run:

```bash
python src/analyze_public_episode.py
```

The included `results/public-expert-episode-001/` makes the analysis reproducible without downloading the full dataset. The same parser was also run on the GMU workstation CPU and reproduced the same core metrics from this included episode; it was a data-analysis replication, not a second policy evaluation. To re-export from a pre-existing LeRobot cache, install LeRobot 0.4.4 and run:

```bash
python src/export_sample_episode.py --dataset-root /path/to/lerobot-pusht
```

The exporter refuses to overwrite the default output directory. Choose a new `--output` path for another extraction.

## References and Attribution
- Dataset: [`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht), revision `v3.0`, commit `b1c3ecbae7f244acc039a3dbc255a00dad1372b9`; MIT license per dataset card.
- Dataset tooling: [Hugging Face LeRobot](https://github.com/huggingface/lerobot), version 0.4.4, Apache-2.0.
- This project uses one public expert simulation demonstration and does not claim to have collected it.
