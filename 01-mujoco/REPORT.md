# MuJoCo — Project Report

**Evidence in this category:** 3 project(s), 29 embedded screenshot(s), 3 MP4 demo video(s), plus source code, result data, and reproduction notes. A completed evidence package means the stated experiment and its records are present; it does not imply broad generalization or robust real-world performance.

## Skills demonstrated

Multibody simulation, feedback control, damped least-squares inverse kinematics, contact-based grasp and placement, and quadruped motion analysis.

## MuJoCo Inverted Pendulum PD Control

**Execution mode:** Custom Implementation / Simulation.  
**Software / models:** MuJoCo 3.17.0, NumPy 2.4.6, Matplotlib 3.11.2, Pillow 12.3.0.

### What was run

The controller uses `τ = clip(−Kp θ − Kd θ̇, −8, 8)` with `Kp=18.0` and `Kd=4.2`. The hinge damping is 0.04 N·m·s/rad. The explicit disturbance pulse is applied only from 3.00 through 3.078 seconds at the simulation timestep.  ## Experimental Setup  Three six-second runs used identical model and controller parameters, changing only initial angle. Raw primary telemetry is `results/response.csv`; additional runs are stored in `results/initial-015/` and `results/initial-040/`. Values in `metrics.json` are computed from recorded state samples.  ## Results  For the primary 0.28 rad start, the run returned to… See the project README for details.

### Results

Stabilized a MuJoCo inverted pendulum from 0.15, 0.28 and 0.40 rad initial tilts and recovered from a 1.1 N·m disturbance pulse.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `primary_run.duration_s` | 6 |
| `primary_run.settling_time_2pct_s` | 0.62 |
| `primary_run.final_angle_rad` | 8.677e-08 |
| `initial_angle_sweep.trial1.settling_time_2pct_s` | 0.62 |
| `initial_angle_sweep.trial2.settling_time_2pct_s` | 0.62 |
| `initial_angle_sweep.trial3.settling_time_2pct_s` | 0.62 |
| `primary_run.initial_angle_rad` | 0.28 |
| `primary_run.kp` | 18 |

**Limitations:** This is a single rigid link with a fixed pivot, simple damping and no sensor noise, delay or actuator model beyond torque saturation. Gains were selected for a clear demonstration, not optimized or compared across a broad operating envelope. The videos and screenshots are visualizations of measured simulation data, not native application captures.

### Result charts

![MuJoCo Inverted Pendulum PD Control: angle response](inverted-pendulum-pd/media/charts/angle-response.png)

<sub>angle response</sub>

![MuJoCo Inverted Pendulum PD Control: control torque](inverted-pendulum-pd/media/charts/control-torque.png)

<sub>control torque</sub>

### Screenshots

![Measured angle response shows initial stabilization and recovery after the torque pulse.](inverted-pendulum-pd/media/screenshots/02-angle-response.png)

<sub>Measured angle response shows initial stabilization and recovery after the torque pulse.</sub>

![Visualization of the measured initial MuJoCo state at 0.28 rad tilt.](inverted-pendulum-pd/media/screenshots/01-initial-state.png)

<sub>Visualization of the measured initial MuJoCo state at 0.28 rad tilt.</sub>

### Demo video

[![Open MuJoCo Inverted Pendulum PD Control demo video](inverted-pendulum-pd/media/screenshots/02-angle-response.png)](inverted-pendulum-pd/media/demo.mp4)

[Open or download the MP4 demo](inverted-pendulum-pd/media/demo.mp4)

**Project files:** [README](inverted-pendulum-pd/README.md) · [Technical notes](inverted-pendulum-pd/technical-notes.md) · [Source code](inverted-pendulum-pd/src) · [Project metadata](inverted-pendulum-pd/project.json) · [Raw metrics](inverted-pendulum-pd/metrics.json).

## Franka Panda IK Pick and Place

**Execution mode:** Custom Implementation / Simulation.  
**Software / models:** mujoco==3.17.0, numpy==2.4.6, scipy==1.17.1, Pillow==12.3.0, matplotlib==3.11.2.

### What was run

Six-dimensional damped least-squares IK combines Cartesian position and rotation-vector residuals. Joint targets drive MuJoCo actuators; the gripper carries the cube through modeled contact. The rendered demonstration shows the simulated scene. The XY chart is derived from the trajectory CSV; crosses indicate commanded targets and rings mark measured placements.

### Results

The simulated Panda grasped, lifted, transferred and released a free rigid cube at two targets. Final XY errors were 7.32 mm and 4.76 mm. Both runs passed the 35 mm XY threshold, 250 mm minimum lift and 140 mm maximum final height.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `.trial1.success` | Yes |
| `.trial2.success` | Yes |
| `.trial1.horizontal_error_m` | 0.007317 |
| `.trial1.peak_cube_height_m` | 0.2983 |
| `.trial2.horizontal_error_m` | 0.004762 |
| `.trial2.peak_cube_height_m` | 0.2984 |

**Limitations:** Two fixed targets in one simulated scene. Contact friction, calibration and real-hardware performance remain untested.

### Screenshots

![Both trials show the recorded XY paths for the gripper and cube.](franka-panda-ik/media/screenshots/09-trajectory.png)

<sub>Both trials show the recorded XY paths for the gripper and cube.</sub>

![The open gripper approaches the cube.](franka-panda-ik/media/screenshots/01-approach.png)

<sub>The open gripper approaches the cube.</sub>

### Demo video

[![Open Franka Panda IK Pick and Place demo video](franka-panda-ik/media/screenshots/09-trajectory.png)](franka-panda-ik/media/demo.mp4)

[Open or download the MP4 demo](franka-panda-ik/media/demo.mp4)

**Project files:** [README](franka-panda-ik/README.md) · [Technical notes](franka-panda-ik/technical-notes.md) · [Source code](franka-panda-ik/src) · [Project metadata](franka-panda-ik/project.json) · [Raw metrics](franka-panda-ik/metrics.json).

## Unitree Go2 Diagonal-Trot Locomotion

**Execution mode:** Custom Implementation; Simulation.  
**Software / models:** MuJoCo 3.17.0, Python 3.12, NumPy, Matplotlib, Pillow.

### What was run

For each joint, tau = kp*(q_des-q) - kd*qdot + qfrc_bias, clipped to actuator limits. FL/RR and FR/RL diagonal pairs receive a pi phase offset. Sinusoidal hip/thigh/calf targets create a simple trot.

### Results

A custom hand-authored gait and joint-space PD controller drives the MuJoCo Go2 forward. Six isolated yaw-polarity trials document that the requested turn direction and upright stability have not yet been achieved together.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `root_z_final_m` | 0.2655 |
| `final_yaw_rad` | 0.2659 |
| `turn_mean_yaw_rate_rad_s` | 0.5335 |
| `root_x_displacement_m` | 2.0509 |
| `root_y_displacement_m` | 0.1543 |
| `turn_yaw_change_rad` | 0.2027 |
| `turn_min_base_height_m` | 0.2614 |
| `max_abs_roll_rad` | 0.2291 |

**Limitations:** The basic forward trot and short positive-yaw pulse now pass the explicit 12-second stability screen. The turn remains open-loop, lasts 0.4 s and is sensitive to gait phase; a longer 3.36 s high-amplitude pulse tipped the model. The configured seed is currently unused, so no stochastic robustness is claimed. No foot-placement feedback, terrain adaptation, disturbance recovery, state estimation, or hardware test is included. The demo replays recorded qpos/qvel states through MuJoCo native offscreen rendering: 12 s simulated over 20 s at 30 FPS.

### Result charts

![Unitree Go2 Diagonal-Trot Locomotion: 01 root trajectory](quadruped-locomotion/media/gmu-cpu-01/charts/01-root-trajectory.png)

<sub>01 root trajectory</sub>

![Unitree Go2 Diagonal-Trot Locomotion: 02 joint motion](quadruped-locomotion/media/gmu-cpu-01/charts/02-joint-motion.png)

<sub>02 joint motion</sub>

### Screenshots

![01 stand](quadruped-locomotion/media/gmu-cpu-01/screenshots/01-stand.png)

<sub>01 stand</sub>

![02 trot forward](quadruped-locomotion/media/gmu-cpu-01/screenshots/02-trot-forward.png)

<sub>02 trot forward</sub>

### Demo video

[![Open Unitree Go2 Diagonal-Trot Locomotion demo video](quadruped-locomotion/media/gmu-cpu-01/screenshots/01-stand.png)](quadruped-locomotion/media/yaw-shortturn-p3-t04/demo.mp4)

[Open or download the MP4 demo](quadruped-locomotion/media/yaw-shortturn-p3-t04/demo.mp4)

**Project files:** [README](quadruped-locomotion/README.md) · [Technical notes](quadruped-locomotion/technical-notes.md) · [Source code](quadruped-locomotion/src) · [Project metadata](quadruped-locomotion/project.json) · [Raw metrics](quadruped-locomotion/metrics.json).

---

Results are tied to the stated implementation mode and test scope. Simulation, public-dataset replay, pretrained inference, fine-tuning, and training from scratch are distinct claims; use the project documentation and source records to interpret each one.
