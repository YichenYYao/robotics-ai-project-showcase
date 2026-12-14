# MATLAB & Control Systems — Project Report

**Evidence in this category:** 3 project(s), 16 embedded screenshot(s), 3 MP4 demo video(s), plus source code, result data, and reproduction notes. A completed evidence package means the stated experiment and its records are present; it does not imply broad generalization or robust real-world performance.

## Skills demonstrated

Classical and optimal control comparison, nonlinear MPC path tracking, planar manipulator dynamics, disturbance analysis, and quantitative response metrics. The recorded controller experiments use SciPy/Python where stated; they are not presented as MATLAB runs.

## PID vs LQR on a Spring–Mass–Damper

**Execution mode:** Custom Implementation / Simulation.  
**Software / models:** numpy==2.4.6, scipy==1.17.1, matplotlib==3.11.2, Pillow==12.3.0.

### What was run

Both controllers include the 2 N equilibrium input. PID adds proportional, integral and velocity feedback. LQR uses a continuous Riccati solution and full state feedback. Settling uses the final pre-disturbance exit from the 2% band. Peak disturbance error is measured from 7 to just before 10 s; RMS uses all 16 seconds. The demo animates a cursor over the saved simulated response and compresses 16 simulated seconds into 16 seconds of video using sampled updates.

### Results

SciPy simulated a one-metre step and a −4 N disturbance from 7.0 to 7.3 s. PID vs LQR measured 23.81% vs 2.37% overshoot, 6.10 vs 1.92 s to settle, 0.1799 vs 0.1746 m peak disturbance error, and 0.1508 vs 0.1581 m RMS tracking error.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `LQR.peak_disturbance_error` | 0.1746 |
| `PID.peak_disturbance_error` | 0.1799 |
| `LQR.overshoot_pct` | 2.3673 |
| `LQR.settling_time_s` | 1.92 |
| `LQR.rms_error` | 0.1581 |
| `PID.overshoot_pct` | 23.8081 |
| `PID.settling_time_s` | 6.1 |
| `PID.rms_error` | 0.1508 |

**Limitations:** One plant and one tuning per controller. The chosen gains trade transient behavior against error integrated across the experiment. No physical hardware or MATLAB execution.

### Result charts

![PID vs LQR on a Spring–Mass–Damper: controller responses](pid-vs-lqr/media/charts/controller-responses.png)

<sub>controller responses</sub>

### Screenshots

![Position, force and tracking error over the simulated response.](pid-vs-lqr/media/screenshots/01-system-overview.png)

<sub>Position, force and tracking error over the simulated response.</sub>

![The cursor shows the initial reference-tracking transient.](pid-vs-lqr/media/screenshots/02-step-response.png)

<sub>The cursor shows the initial reference-tracking transient.</sub>

### Demo video

[![Open PID vs LQR on a Spring–Mass–Damper demo video](pid-vs-lqr/media/screenshots/01-system-overview.png)](pid-vs-lqr/media/demo.mp4)

[Open or download the MP4 demo](pid-vs-lqr/media/demo.mp4)

**Project files:** [README](pid-vs-lqr/README.md) · [Technical notes](pid-vs-lqr/technical-notes.md) · [Source code](pid-vs-lqr/src) · [Project metadata](pid-vs-lqr/project.json) · [Raw metrics](pid-vs-lqr/metrics.json).

## SciPy Nonlinear MPC Trajectory Tracking

**Execution mode:** Custom Implementation / Simulation.  
**Software / models:** NumPy 1.26.4, SciPy 1.11.4, Matplotlib 3.8.4, Pillow 10.2.0.

### What was run

State is `(x, y, ψ)`, speed is constant, and steering controls yaw rate through the bicycle wheelbase. The reference is a smooth sinusoidal road with analytically computed tangent heading and curvature. The objective penalizes lateral deviation, heading error, steering magnitude and change. Steering is constrained to ±0.55 rad. A +0.30 rad heading impulse is injected at 7.5 seconds.  ## Experimental Setup  The simulation ran for 22 seconds at a 50 ms step (440 recorded samples), with 0.35 m wheelbase and 0.70 m/s speed. The initial state was 0 m longitudinal, −0.45 m lateral and +0.12 rad heading. Metrics are… See the project README for details.

### Results

A SciPy SLSQP MPC tracked a curved path for 22 seconds and recovered from a 0.30 rad yaw impulse with 9.2 mm post-disturbance RMS lateral error.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `final_lateral_error_m` | -0.006859 |
| `duration_s` | 22 |
| `speed_mps` | 0.7 |
| `rms_lateral_error_m` | 0.0978 |
| `max_abs_lateral_error_m` | 0.4915 |
| `post_disturbance_rms_lateral_error_m` | 0.009197 |
| `final_x_m` | 14.609 |
| `optimizer_success_rate` | 1 |

**Limitations:** The vehicle is a kinematic bicycle at fixed speed without tire dynamics, actuator lag, sensor noise, collision checking or obstacles. The route is a mathematical curve, not a real road map. There is one disturbance and no baseline controller comparison. This is a custom SciPy implementation, not MATLAB or Simulink.

### Result charts

![SciPy Nonlinear MPC Trajectory Tracking: disturbance recovery](model-predictive-control/media/charts/disturbance-recovery.png)

<sub>disturbance recovery</sub>

![SciPy Nonlinear MPC Trajectory Tracking: lateral error](model-predictive-control/media/charts/lateral-error.png)

<sub>lateral error</sub>

### Screenshots

![Measured bicycle trajectory plotted against the mathematical reference route.](model-predictive-control/media/screenshots/01-route-overview.png)

<sub>Measured bicycle trajectory plotted against the mathematical reference route.</sub>

![Time series of measured lateral tracking error with disturbance time indicated.](model-predictive-control/media/screenshots/02-lateral-error.png)

<sub>Time series of measured lateral tracking error with disturbance time indicated.</sub>

### Demo video

[![Open SciPy Nonlinear MPC Trajectory Tracking demo video](model-predictive-control/media/screenshots/01-route-overview.png)](model-predictive-control/media/demo.mp4)

[Open or download the MP4 demo](model-predictive-control/media/demo.mp4)

**Project files:** [README](model-predictive-control/README.md) · [Technical notes](model-predictive-control/technical-notes.md) · [Source code](model-predictive-control/src) · [Project metadata](model-predictive-control/project.json) · [Raw metrics](model-predictive-control/metrics.json).

## Planar 2R Robotic Arm Dynamics

**Execution mode:** Custom Implementation / Simulation.  
**Software / models:** Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, Pillow 13.0.0, FFmpeg 6.1.1.

### What was run

Custom planar 2R model and computed-torque controller, integrated with SciPy solve_ivp DOP853. MATLAB and Simulink were not used.

### Results

A 15-second SciPy simulation integrated a nonlinear 2R arm model at 100 Hz, tracked joint references through a 0.2-second disturbance, and recorded torques and end-effector error.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `end_effector_final_error_m` | 1.241e-16 |
| `duration_s` | 15 |
| `joint_rms_tracking_error_rad_after_1s` | 0.0801 |
| `end_effector_rms_tracking_error_m_after_1s` | 0.0245 |
| `solver_rtol` | 1e-09 |
| `solver_atol` | 1e-11 |
| `max_abs_torque_Nm` | 8 |
| `torque_saturation_fraction` | 0.006329 |

**Limitations:** Ideal planar two-link rigid model with no payload, contacts, link collision, joint limits, actuator bandwidth, backlash or sensor noise. Computed-torque controller uses the same exact dynamics as the plant. This is a custom simulation, not a physical robot result.

### Result charts

![Planar 2R Robotic Arm Dynamics: 02 joint angle tracking](robotic-arm-dynamics/media/run-03/charts/02-joint-angle-tracking.png)

<sub>02 joint angle tracking</sub>

![Planar 2R Robotic Arm Dynamics: 03 joint velocity response](robotic-arm-dynamics/media/run-03/charts/03-joint-velocity-response.png)

<sub>03 joint velocity response</sub>

### Screenshots

![Actual and reference joint angles from the 15-second SciPy dynamics run.](robotic-arm-dynamics/media/run-03/screenshots/02-joint-angle-tracking.png)

<sub>Actual and reference joint angles from the 15-second SciPy dynamics run.</sub>

![Actual and reference joint velocities during the simulated trajectory.](robotic-arm-dynamics/media/run-03/screenshots/03-joint-velocity-response.png)

<sub>Actual and reference joint velocities during the simulated trajectory.</sub>

### Demo video

[![Open Planar 2R Robotic Arm Dynamics demo video](robotic-arm-dynamics/media/run-03/screenshots/02-joint-angle-tracking.png)](robotic-arm-dynamics/media/run-03/demo.mp4)

[Open or download the MP4 demo](robotic-arm-dynamics/media/run-03/demo.mp4)

**Project files:** [README](robotic-arm-dynamics/README.md) · [Technical notes](robotic-arm-dynamics/technical-notes.md) · [Source code](robotic-arm-dynamics/src) · [Project metadata](robotic-arm-dynamics/project.json) · [Raw metrics](robotic-arm-dynamics/metrics.json).

---

Results are tied to the stated implementation mode and test scope. Simulation, public-dataset replay, pretrained inference, fine-tuning, and training from scratch are distinct claims; use the project documentation and source records to interpret each one.
