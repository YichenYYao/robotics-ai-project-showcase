# Nonlinear MPC Trajectory Tracking

## Overview

This project implements nonlinear receding-horizon path tracking for a kinematic bicycle. SciPy SLSQP chooses a bounded steering sequence at each control step. A measured yaw impulse tests disturbance recovery.

## Technical Objectives

- Track a smooth curved reference path from a displaced initial state.
- Recompute a finite-horizon steering plan at each simulation step.
- Measure lateral error, steering, optimizer convergence and post-disturbance recovery.

## Technology Stack

Python 3.12, NumPy 1.26.4, SciPy 1.11.4, Matplotlib 3.8.4, Pillow 10.2.0 and FFmpeg 7.1.2. Executed on the GMU workstation CPU. The workstation RTX GPUs were available but unused for this CPU optimization.

## System Architecture

`src/run.py` advances a kinematic bicycle and uses SciPy SLSQP to minimize predicted lateral error, heading error, control effort and steering changes across a 14-step horizon. It applies the first steering action, shifts the previous solution as a warm start and solves again. `src/render_media.py` converts the recorded telemetry to charts, 1080p result cards and a 22-second H.264 replay. The replay covers the 22 simulated seconds at real-time playback.

## Method

State is `(x, y, ψ)`, speed is constant, and steering controls yaw rate through the bicycle wheelbase. The reference is a smooth sinusoidal road with analytically computed tangent heading and curvature. The objective penalizes lateral deviation, heading error, steering magnitude and change. Steering is constrained to ±0.55 rad. A +0.30 rad heading impulse is injected at 7.5 seconds.

## Experimental Setup

The simulation ran for 22 seconds at a 50 ms step (440 recorded samples), with 0.35 m wheelbase and 0.70 m/s speed. The initial state was 0 m longitudinal, −0.45 m lateral and +0.12 rad heading. Metrics are computed from `results/trajectory.csv` and `results/metrics.json`.

## Results

The optimizer reported success at every step. RMS lateral error over the entire run was 0.0978 m, including the initial transient. After the yaw impulse, RMS lateral error was 0.00920 m. Final lateral error was −0.00686 m at x = 14.61 m. Steering reached its configured 0.55 rad limit during the initial correction. These metrics describe this simulated kinematic model and tested path only.

## Limitations

The vehicle is a kinematic bicycle at fixed speed without tire dynamics, actuator lag, sensor noise, collision checking or obstacles. The route is a mathematical curve, not a real road map. There is one disturbance and no baseline controller comparison. This is a custom SciPy implementation, not MATLAB or Simulink.

## Artifacts

- `src/run.py`: MPC and simulation.
- `configs/mpc.json`: model and disturbance parameters.
- `results/trajectory.csv`: recorded state and control telemetry.
- `media/charts/`: measured path, tracking error and steering figures.
- `media/screenshots/`: five 1920×1080 cards; `media/demo.mp4` is a telemetry visualization.

## Installation

Use Python 3.12 in an isolated project environment and install the pinned dependencies in `requirements.txt`.

## Reproduction Instructions

See [`reproduction.md`](reproduction.md). Run the simulation to a fresh output directory if you change the runner; preserve the published `results/` data.

## References

- SciPy optimization documentation: <https://docs.scipy.org/doc/scipy/reference/optimize.html>
- SciPy source repository and BSD-3-Clause license: <https://github.com/scipy/scipy>

## Attribution

The bicycle model, reference, cost function and runner are custom project code. SciPy provides the numerical constrained optimizer.
