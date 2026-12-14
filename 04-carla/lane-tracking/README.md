# CARLA Autonomous Lane Following

## Overview

A 15-second Town10HD_Opt rollout traveled 47.16 m with zero collision events, 1.48 cm RMS lane-center error and 3.68 cm maximum absolute error.

## Technical objectives and architecture

CARLA runs synchronously at a 50 ms tick. A waypoint lookahead guides steering, and proportional speed feedback selects throttle or brake. The chase camera is simulator output, recorded in sync with control and resized to 1080p.

## Technology stack and experimental setup

CARLA 0.9.15, Python 3.10, FFmpeg 6.1.1 on an NVIDIA GeForce RTX 3090 workstation. See [the recorded configuration](configs/environment.json) and [entry point](runs/gmu-05/run.py).

## Results

- [Metrics](metrics.json)
- [Original experiment output](runs/gmu-05/results/trajectory.csv)
- [Demo](media/demo.mp4)

## Limitations

Single non-junction route without other traffic. Lane reference comes from the simulator map. Earlier failed independent trials are retained under runs/.

## Installation and reproduction

See [dependency versions](requirements.txt) and the [experiment instructions](reproduction.md).

## References and attribution

See [upstream sources](sources.md) and [Chinese technical notes](technical-notes.md).

## Screenshots

- [01-frame-0008](media/screenshots/01-frame-0008.png) · Initial chase-camera view after the vehicle starts controlled motion.
- [02-frame-0065](media/screenshots/02-frame-0065.png) · Early closed-loop tracking along the simulator lane.
- [03-frame-0119](media/screenshots/03-frame-0119.png) · The vehicle follows the mapped lane mid-run.
- [04-frame-0173](media/screenshots/04-frame-0173.png) · The chase camera records continued lane following.
- [05-frame-0224](media/screenshots/05-frame-0224.png) · The vehicle remains centered as the trial progresses.
- [06-frame-0278](media/screenshots/06-frame-0278.png) · The camera shows the final segment of the validated run.

## Forward-camera verification

A separate [windshield camera replay](runs/gmu-06-first-person/demo.mp4) repeated the controller on the same map for 300 ticks. It recorded 47.16 m traveled, 1.48 cm RMS lane-center error and zero collision events. The forward-camera view is reproducible from its [run source](runs/gmu-06-first-person/run.py). The [reference-path chart](media/charts/route.png) and [lateral-error chart](media/charts/lateral-error.png) use the original successful chase-camera trial.
