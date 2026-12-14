# Planar 2R Robotic Arm Dynamics

## Overview

This custom Python/SciPy project models a two-link planar manipulator with nonlinear rigid-body dynamics, gravity, Coriolis terms, viscous friction, computed-torque tracking and an external torque pulse. It integrates a 15-second simulation and exports joint state, torque, and end-effector data at 100 Hz. No MATLAB/Simulink license or robotics simulator was used.

## Technical Objectives

- Implement forward kinematics and nonlinear forward dynamics for a 2R arm.
- Track a smooth joint-space reference with model-based computed-torque control.
- Apply a measured 0.2-second disturbance pulse and preserve joint angles, speeds, accelerations and torques.
- Export a local linear state-space approximation and browser-friendly link geometry samples.

## Technology Stack

Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, Pillow 13.0.0 and FFmpeg 6.1.1. The experiment ran on the GMU workstation CPU; the workstation GPUs were not used.

## System Architecture

The state is `x = [q1, q2, dq1, dq2]`. A two-link uniform-rod model provides mass matrix `M(q)`, velocity-product term `C(q,dq)`, gravity torque `G(q)`, and viscous damping `B*dq`. A computed-torque law generates joint torque targets, limited to ±8 N·m. SciPy's DOP853 solver integrates the four-state ODE at fixed 10 ms output samples. Forward kinematics maps each joint state to elbow and end-effector positions in the vertical X-Z plane.

## Algorithm Explanation

For desired joint references `(qd, dqd, ddqd)`, the controller forms `ddq_cmd = ddqd + Kp(qd-q) + Kd(dqd-dq)` and requests `tau = M*ddq_cmd + C + G + B*dq`. The actuator command is clipped before the external torque pulse is applied. Forward dynamics then solve `M*qdd = tau + tau_disturbance - C - G - B*dq`. This is a fully simulated custom model; it is not hardware data or a MuJoCo/Isaac replay.

## Implementation Details

- `src/simulate_2r.py` contains the dynamics, controller, integration and visualization.
- `src/export_web_data.py` converts the recorded trajectory into a compact link-geometry JSON and finite-difference state-space linearization.
- `configs/model.json` records masses, lengths, friction, controller gains and torque limits.
- `results/run-03/trajectory.csv` is the canonical 1,501-sample output. `web-trajectory.json` records joint positions and link endpoints in X-Z coordinates.
- `results/run-03/state-space-linearization.json` is a local first-order approximation at the initial reference pose, not the full nonlinear model.

## Experimental Setup

A 15 s trajectory was integrated with 100 Hz output sampling (1,501 samples), using `solve_ivp(method="DOP853", rtol=1e-9, atol=1e-11)`. Joint 1 received a +0.8 N·m pulse and joint 2 a −0.5 N·m pulse from 4.5 s to 4.7 s. The initial joints were −0.35 rad and +0.25 rad. Link lengths were 0.45 m and 0.36 m, with masses 1.20 kg and 0.80 kg.

## Results

- Joint-position RMS tracking error after the initial 1 s: 0.0801 rad.
- End-effector RMS path error after 1 s: 0.02455 m.
- Final end-effector error: `1.24e-16 m` relative to the final reference sample.
- Maximum absolute commanded torque: 8.0 N·m; the torque limit was active for 0.63% of recorded samples.
- The disturbance interval and response are visible in `04-joint-torque-disturbance.png` and the time-series CSV.

These values describe the specified simplified model and gains. They do not predict a particular physical robot's performance.

## Limitations

The arm is planar, with two uniform rigid links and no payload, contact, flexible joints, actuator bandwidth, sensor noise, backlash, or link collision. The disturbance is an externally injected torque pulse. The controller uses the same exact model used by the simulator, so this is a nominal computed-torque experiment rather than a robustness study. Joint limits were not imposed.

## Installation

Use the project-local Python environment and system FFmpeg. See `requirements.txt`; no system-wide packages were installed. The output video is a 1920×1080 H.264 Matplotlib rendering of the integrated states, not a screen recording of a robotics GUI.

## Reproduction Instructions

See [reproduction.md](reproduction.md). Always use a new run directory; the accepted run is `results/run-03`.

## References

- [MIT Underactuated Robotics — Multibody Dynamics](https://underactuated.csail.mit.edu/multibody.html)
- [SciPy `solve_ivp` reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html)
- [SciPy license](https://github.com/scipy/scipy/blob/main/LICENSE.txt)

## Attribution

The robot equations, controller, simulation script, plots and trajectory are a custom implementation. The general manipulator dynamics structure follows standard Lagrangian rigid-body mechanics. SciPy provides the ODE solver; no external robot mesh, pretrained model, or dataset is used. No public source license has been assigned to the custom project code.
