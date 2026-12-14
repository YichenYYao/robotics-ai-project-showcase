# MATLAB & Control Systems — Category Report

**Evidence package:** 3 completed project(s), 16 indexed screenshot(s), and 3 representative demo video(s). Completion means the source, results, documentation, and evidence were collected for the stated scope; it does not mean every learned policy achieved robust performance.

## Demonstrated capabilities

Classical and optimal control comparison, nonlinear MPC path tracking, planar manipulator dynamics, disturbance analysis, and quantitative response metrics. The recorded controller experiments use SciPy/Python where stated; they are not presented as MATLAB runs.

## Project records

### PID vs LQR on a Spring–Mass–Damper

- **Execution mode:** Custom Implementation / Simulation.
- **Technologies:** numpy==2.4.6, scipy==1.17.1, matplotlib==3.11.2, Pillow==12.3.0.
- **Implementation:** Both controllers include the 2 N equilibrium input. PID adds proportional, integral and velocity feedback. LQR uses a continuous Riccati solution and full state feedback. Settling uses the final pre-disturbance exit from the 2% band. Peak disturbance error is measured from 7 to just before 10 s; RMS uses all 16 seconds. The demo animates a cursor over the saved simulated response and compresses 16 simulated seconds into 16 seconds of video using sampled updates.
- **Measured result:** SciPy simulated a one-metre step and a −4 N disturbance from 7.0 to 7.3 s. PID vs LQR measured 23.81% vs 2.37% overshoot, 6.10 vs 1.92 s to settle, 0.1799 vs 0.1746 m peak disturbance error, and 0.1508 vs 0.1581 m RMS tracking error.
- **Limitations:** One plant and one tuning per controller. The chosen gains trade transient behavior against error integrated across the experiment. No physical hardware or MATLAB execution.
- **Evidence:** [README](pid-vs-lqr/README.md) · [Technical notes](pid-vs-lqr/technical-notes.md) · [Source code](pid-vs-lqr/src) · [Metadata](pid-vs-lqr/project.json) · [Metrics](pid-vs-lqr/metrics.json) · [Demo video](pid-vs-lqr/media/demo.mp4) · [Screenshots](pid-vs-lqr/media/screenshots/).

### SciPy Nonlinear MPC Trajectory Tracking

- **Execution mode:** Custom Implementation / Simulation.
- **Technologies:** NumPy 1.26.4, SciPy 1.11.4, Matplotlib 3.8.4, Pillow 10.2.0.
- **Implementation:** State is `(x, y, ψ)`, speed is constant, and steering controls yaw rate through the bicycle wheelbase. The reference is a smooth sinusoidal road with analytically computed tangent heading and curvature. The objective penalizes lateral deviation, heading error, steering magnitude and change. Steering is constrained to ±0.55 rad. A +0.30 rad heading impulse is injected at 7.5 seconds.

## Experimental Setup

The simulation ran for 22 seconds at a 50 ms step (440 recorded samples), with 0.35 m wheelbase and 0.70… See the full project README and technical notes.
- **Measured result:** A SciPy SLSQP MPC tracked a curved path for 22 seconds and recovered from a 0.30 rad yaw impulse with 9.2 mm post-disturbance RMS lateral error.
- **Limitations:** The vehicle is a kinematic bicycle at fixed speed without tire dynamics, actuator lag, sensor noise, collision checking or obstacles. The route is a mathematical curve, not a real road map. There is one disturbance and no baseline controller comparison. This is a custom SciPy implementation, not MATLAB or Simulink.
- **Evidence:** [README](model-predictive-control/README.md) · [Technical notes](model-predictive-control/technical-notes.md) · [Source code](model-predictive-control/src) · [Metadata](model-predictive-control/project.json) · [Metrics](model-predictive-control/metrics.json) · [Demo video](model-predictive-control/media/demo.mp4) · [Screenshots](model-predictive-control/media/screenshots/).

### Planar 2R Robotic Arm Dynamics

- **Execution mode:** Custom Implementation / Simulation.
- **Technologies:** Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, Pillow 13.0.0, FFmpeg 6.1.1.
- **Implementation:** Custom planar 2R model and computed-torque controller, integrated with SciPy solve_ivp DOP853. MATLAB and Simulink were not used.
- **Measured result:** A 15-second SciPy simulation integrated a nonlinear 2R arm model at 100 Hz, tracked joint references through a 0.2-second disturbance, and recorded torques and end-effector error.
- **Limitations:** Ideal planar two-link rigid model with no payload, contacts, link collision, joint limits, actuator bandwidth, backlash or sensor noise. Computed-torque controller uses the same exact dynamics as the plant. This is a custom simulation, not a physical robot result.
- **Evidence:** [README](robotic-arm-dynamics/README.md) · [Technical notes](robotic-arm-dynamics/technical-notes.md) · [Source code](robotic-arm-dynamics/src) · [Metadata](robotic-arm-dynamics/project.json) · [Metrics](robotic-arm-dynamics/metrics.json) · [Demo video](robotic-arm-dynamics/media/run-03/demo.mp4) · [Screenshots](robotic-arm-dynamics/media/run-03/screenshots/).

## Reproduction and interpretation

Use the linked project README and `reproduction.md` for the exact commands and pinned dependencies. The project metadata records execution mode, environment, sources, and licensing notes. Pretrained inference, fine-tuning, open-source reproduction, and custom implementation are labeled separately; do not infer real-hardware validation from simulation results.
