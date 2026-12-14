# MuJoCo Inverted Pendulum PD Control

## Overview

A single-link inverted pendulum is stabilized around the upright position using a bounded PD torque controller. Three independent six-second simulations begin at 0.15, 0.28 and 0.40 rad. Each includes a reproducible 1.1 N·m disturbance pulse from 3.00 to 3.08 seconds.

## Technical Objectives

- Build an unstable upright pendulum in MuJoCo.
- Implement and verify a PD feedback controller with actuator saturation.
- Measure response to distinct initial tilts and an external torque disturbance.

## Technology Stack

MuJoCo 3.17.0, Python 3.12, NumPy 2.4.6, Matplotlib 3.11.2 and Pillow 12.3.0. The physics simulation ran on the GMU workstation CPU. Its RTX GPUs were not used by MuJoCo for this task.

## System Architecture

The MJCF model defines a hinged rod and bob under gravity. `src/run.py` reads joint position and velocity each 2 ms step, computes PD torque, clips it to ±8 N·m, applies the external pulse through `qfrc_applied`, advances MuJoCo and records telemetry. `src/render_media.py` creates charts and a 1080p visualization from the resulting CSV. The MP4 is a telemetry-driven visualization, not a recording from MuJoCo's native GUI.

## Method

The controller uses `τ = clip(−Kp θ − Kd θ̇, −8, 8)` with `Kp=18.0` and `Kd=4.2`. The hinge damping is 0.04 N·m·s/rad. The explicit disturbance pulse is applied only from 3.00 through 3.078 seconds at the simulation timestep.

## Experimental Setup

Three six-second runs used identical model and controller parameters, changing only initial angle. Raw primary telemetry is `results/response.csv`; additional runs are stored in `results/initial-015/` and `results/initial-040/`. Values in `metrics.json` are computed from recorded state samples.

## Results

For the primary 0.28 rad start, the run returned to within the 2% initial-angle band 0.62 seconds after the disturbance began; maximum absolute angle in the 3–4 second disturbance/recovery window was 0.01457 rad. The final sampled angle was approximately zero. All three tested initial angles produced the same 0.62 second settling time under the stated definition. This only describes this small simulated model and these selected conditions.

## Limitations

This is a single rigid link with a fixed pivot, simple damping and no sensor noise, delay or actuator model beyond torque saturation. Gains were selected for a clear demonstration, not optimized or compared across a broad operating envelope. The videos and screenshots are visualizations of measured simulation data, not native application captures.

## Artifacts

- `configs/pendulum.xml`: MuJoCo MJCF model.
- `src/run.py`: simulation, PD controller and telemetry export.
- `src/render_media.py`: figures and H.264 telemetry replay.
- `results/`: primary and independent initial-angle runs.
- `media/`: five 1920×1080 screenshots, charts and demo.

## Installation

Use Python 3.12 and install the pinned packages listed in `requirements.txt` in an isolated project environment.

## Reproduction Instructions

See [`reproduction.md`](reproduction.md). Always create fresh output directories to preserve prior run data.

## References

- MuJoCo documentation: <https://mujoco.readthedocs.io/en/stable/>
- MuJoCo source repository: <https://github.com/google-deepmind/mujoco>

## Attribution

The XML model and controller are custom project code using the MuJoCo physics engine. The MuJoCo engine is Apache-2.0; see `sources.md`.
