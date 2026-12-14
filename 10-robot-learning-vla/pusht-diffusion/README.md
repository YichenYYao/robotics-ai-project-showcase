# LeRobot PushT Diffusion Policy

## Overview

The released checkpoint succeeded on 5 of 8 rollout seeds. Mean cumulative reward was 104.52 and mean maximum reward was 0.9920.

## Technical objectives and architecture

The released pixel-based Diffusion Policy was evaluated in gym-pusht using LeRobot. Image observations and agent state condition the model, which predicts a sequence of actions. The 1080p demo combines two successful simulator recordings in order at the original 10 fps.

## Technology stack and experimental setup

LeRobot 0.4.4, gym-pusht 0.1.8, PyTorch 2.10.0 (CUDA 12.8), Transformers 4.57.6 on an NVIDIA GeForce RTX 3090 workstation. See [the recorded configuration](configs/environment.json) and [entry point](src/run.sh).

## Results

- [Metrics](metrics.json)
- [Original experiment output](runs/gmu-02/eval/eval_info.json)
- [Demo](media/demo.mp4)

## Limitations

Eight simulator episodes with one released checkpoint. The edited demo shows two successes while the original videos and metrics retain all outcomes. We evaluated the public checkpoint.

## Installation and reproduction

See [dependency versions](requirements.txt) and the [experiment instructions](reproduction.md).

## References and attribution

See [upstream sources](sources.md) and [Chinese technical notes](technical-notes.md).

## Screenshots

- [episode-2-frame-006](media/screenshots/episode-2-frame-006.png) · Successful rollout 2 at its early stage.
- [episode-2-frame-052](media/screenshots/episode-2-frame-052.png) · Successful rollout 2 at its middle stage.
- [episode-2-frame-098](media/screenshots/episode-2-frame-098.png) · Successful rollout 2 at its late stage.
- [episode-3-frame-008](media/screenshots/episode-3-frame-008.png) · Successful rollout 3 at its early stage.
- [episode-3-frame-064](media/screenshots/episode-3-frame-064.png) · Successful rollout 3 at its middle stage.
- [episode-3-frame-121](media/screenshots/episode-3-frame-121.png) · Successful rollout 3 at its late stage.

## Public dataset sample

A separate [trajectory chart](media/charts/public-demo-trajectory.png) and [CSV](results/public-demo-episode-0.csv) visualize the agent state and target action from the public demonstration dataset, episode 0. The tabular dataset revision is `7628202a2180972f291ba1bc6723834921e72c19`. The dataset sample was visualized independently from the eight evaluated simulator episodes.
