# CARLA A* Route Planning and Closed-loop Navigation

## Overview

This project constructs a directed graph from CARLA driving waypoints, plans a route with A*, and executes a vehicle controller against that route in CARLA 0.9.15. It records the planned waypoints, synchronized camera frames, vehicle states and control inputs.

## Technical Objectives

- Plan a directed route through CARLA driving waypoints with A*.
- Track the route with a simulated vehicle controller.
- Preserve synchronized camera frames, vehicle state, route progress and control commands.

## System Architecture

The planner reads the CARLA map waypoint graph and writes an ordered global route. A lookahead controller consumes that route and current vehicle pose; CARLA advances in synchronous fixed 50 ms steps. The RGB camera and state logger share the simulator frame ID and timestamp.

## Algorithm Explanation

A* expands `Waypoint.next(2.0)` successors, with 2 m nominal edges. The edge cost is planar waypoint distance, and Euclidean distance to the goal is the heuristic. A vehicle controller selects a waypoint four route indices ahead; heading error determines steering, and a proportional speed error determines throttle or braking.

## Implementation Details

- `src/run_route.py`: route search, closed-loop control, synchronized RGB capture and CSV/JSON logging.
- `src/run_guarded.sh`: isolated CARLA process launcher and combined GPU-memory watchdog.
- `src/encode_media.sh`: H.264 encoding, frame sampling and decode validation.
- `src/render_media.py`: charts and screenshots derived from saved CARLA frames and telemetry.
- `configs/run.json`: route selection, controller and simulator settings.
- `runs/`: immutable per-experiment outputs.

## Experimental Setup

CARLA 0.9.15, Town10HD_Opt, synchronous simulation at 20 Hz, and a Lincoln MKZ simulator vehicle. Rendering ran on an NVIDIA RTX 3090; route search and control ran on CPU. The project environment versions are recorded in [environment.json](environment.json).

## Results

The validated `route-astar-02` run expanded 60 waypoint nodes and produced a 67.18 m route with 34 waypoints. Over 12.3 simulated seconds, the vehicle traveled 58.82 m and ended 3.80 m from the goal, within the configured 4 m tolerance. The run recorded 246 synchronized samples at 20 Hz and zero collision events. The result comes from `runs/route-astar-02/metrics.json` and its CSV traces.

The first attempt is preserved as `route-astar-01`: its valid A* route was 1,080 m long and the vehicle did not reach the goal within the 45 s run limit. Candidate selection was tightened in a new run; the original attempt was not overwritten.

## Limitations

The experiment uses CARLA's Town10HD_Opt map and spawn points, with no traffic participants. The A* graph is derived from the CARLA map API rather than a sensor-built map. The run demonstrates simulation route planning and waypoint tracking, not deployment on a real vehicle. The initial unsuccessful attempt is included to show the route-length selection issue and its correction.

## Installation

Use CARLA 0.9.15 and its matching Python API in an isolated Python 3.10 environment. The Python API ships with the CARLA distribution. No external training dataset or model checkpoint is required.

## Reproduction Instructions

See [reproduction.md](reproduction.md) for the command sequence and output checks. Each run must use a new output directory.

## References and Attribution

The project uses CARLA's official [0.9.15 release](https://github.com/carla-simulator/carla/releases/tag/0.9.15), [Python API](https://carla.readthedocs.io/en/0.9.15/python_api/), and Town map assets. Project code and CARLA code are MIT licensed; CARLA simulation assets are CC-BY and require upstream attribution. See [sources.md](sources.md) before redistribution.
