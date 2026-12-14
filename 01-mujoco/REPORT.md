# MuJoCo — Category Report

**Evidence package:** 3 completed project(s), 20 indexed screenshot(s), and 3 representative demo video(s). Completion means the source, results, documentation, and evidence were collected for the stated scope; it does not mean every learned policy achieved robust performance.

## Demonstrated capabilities

Multibody physics simulation, feedback control, damped least-squares inverse kinematics, contact-based grasp and placement, and quadruped motion analysis.

## Project records

### MuJoCo Inverted Pendulum PD Control

- **Execution mode:** Custom Implementation / Simulation.
- **Technologies:** MuJoCo 3.17.0, NumPy 2.4.6, Matplotlib 3.11.2, Pillow 12.3.0.
- **Implementation:** The controller uses `τ = clip(−Kp θ − Kd θ̇, −8, 8)` with `Kp=18.0` and `Kd=4.2`. The hinge damping is 0.04 N·m·s/rad. The explicit disturbance pulse is applied only from 3.00 through 3.078 seconds at the simulation timestep.

## Experimental Setup

Three six-second runs used identical model and controller parameters, changing only initial angle. Raw primary telemetry is `results/response.csv`; additional runs are stored in `results/initial-015/` and `results/initial-040/`. Values in `metrics.json` are computed… See the full project README and technical notes.
- **Measured result:** Stabilized a MuJoCo inverted pendulum from 0.15, 0.28 and 0.40 rad initial tilts and recovered from a 1.1 N·m disturbance pulse.
- **Limitations:** This is a single rigid link with a fixed pivot, simple damping and no sensor noise, delay or actuator model beyond torque saturation. Gains were selected for a clear demonstration, not optimized or compared across a broad operating envelope. The videos and screenshots are visualizations of measured simulation data, not native application captures.
- **Evidence:** [README](inverted-pendulum-pd/README.md) · [Technical notes](inverted-pendulum-pd/technical-notes.md) · [Source code](inverted-pendulum-pd/src) · [Metadata](inverted-pendulum-pd/project.json) · [Metrics](inverted-pendulum-pd/metrics.json) · [Demo video](inverted-pendulum-pd/media/demo.mp4) · [Screenshots](inverted-pendulum-pd/media/screenshots/).

### Franka Panda IK Pick and Place

- **Execution mode:** Custom Implementation / Simulation.
- **Technologies:** mujoco==3.17.0, numpy==2.4.6, scipy==1.17.1, Pillow==12.3.0, matplotlib==3.11.2.
- **Implementation:** Six-dimensional damped least-squares IK combines Cartesian position and rotation-vector residuals. Joint targets drive MuJoCo actuators; the gripper carries the cube through modeled contact. The rendered demonstration shows the simulated scene. The XY chart is derived from the trajectory CSV; crosses indicate commanded targets and rings mark measured placements.
- **Measured result:** The simulated Panda grasped, lifted, transferred and released a free rigid cube at two targets. Final XY errors were 7.32 mm and 4.76 mm. Both runs passed the 35 mm XY threshold, 250 mm minimum lift and 140 mm maximum final height.
- **Limitations:** Two fixed targets in one simulated scene. Contact friction, calibration and real-hardware performance remain untested.
- **Evidence:** [README](franka-panda-ik/README.md) · [Technical notes](franka-panda-ik/technical-notes.md) · [Source code](franka-panda-ik/src) · [Metadata](franka-panda-ik/project.json) · [Metrics](franka-panda-ik/metrics.json) · [Demo video](franka-panda-ik/media/demo.mp4) · [Screenshots](franka-panda-ik/media/screenshots/).

### Unitree Go2 Diagonal-Trot Locomotion

- **Execution mode:** Custom Implementation; Simulation.
- **Technologies:** MuJoCo 3.17.0, Python 3.12, NumPy, Matplotlib, Pillow.
- **Implementation:** For each joint, tau = kp*(q_des-q) - kd*qdot + qfrc_bias, clipped to actuator limits. FL/RR and FR/RL diagonal pairs receive a pi phase offset. Sinusoidal hip/thigh/calf targets create a simple trot.
- **Measured result:** A custom hand-authored gait and joint-space PD controller drives the MuJoCo Go2 forward. Six isolated yaw-polarity trials document that the requested turn direction and upright stability have not yet been achieved together.
- **Limitations:** The basic forward trot and short positive-yaw pulse now pass the explicit 12-second stability screen. The turn remains open-loop, lasts 0.4 s and is sensitive to gait phase; a longer 3.36 s high-amplitude pulse tipped the model. The configured seed is currently unused, so no stochastic robustness is claimed. No foot-placement feedback, terrain adaptation, disturbance recovery, state estimation, or hardware test is included. The demo replays recorded qpos/qvel states through MuJoCo native offscreen rendering: 12 s simulated over 20 s at 30 FPS.
- **Evidence:** [README](quadruped-locomotion/README.md) · [Technical notes](quadruped-locomotion/technical-notes.md) · [Source code](quadruped-locomotion/src) · [Metadata](quadruped-locomotion/project.json) · [Metrics](quadruped-locomotion/metrics.json) · [Demo video](quadruped-locomotion/media/yaw-shortturn-p3-t04/demo.mp4) · [Screenshots](quadruped-locomotion/media/screenshots/).

## Reproduction and interpretation

Use the linked project README and `reproduction.md` for the exact commands and pinned dependencies. The project metadata records execution mode, environment, sources, and licensing notes. Pretrained inference, fine-tuning, open-source reproduction, and custom implementation are labeled separately; do not infer real-hardware validation from simulation results.
