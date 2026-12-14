# Go2 Diagonal-Trot Locomotion in MuJoCo

## Overview
A custom joint-space PD controller drives the Unitree Go2 model from MuJoCo Menagerie through a stand, forward trot, commanded turn, and forward trot. The 12-second physics run was executed on the GMU workstation CPU and its saved states were rendered locally with MuJoCo's offscreen renderer. The MP4 is a time-compressed replay of recorded simulation states (12 seconds of simulation shown over 20 seconds); it is not a live capture.

## Technical Objectives
- Load and step a free-floating quadruped MJCF model in MuJoCo.
- Generate diagonal-pair joint targets and apply torque-limited feedback with gravity/bias compensation.
- Export time-stamped base, joint, contact, and actuator data for analysis and web visualization.

## Technology Stack and Architecture
MuJoCo 3.17.0, Python 3.12, NumPy, Matplotlib and Pillow. `src/run_gait.py` loads the Menagerie scene, computes targets at every 2 ms physics step, records at 50 Hz, and writes CSV plus JSON. `src/render_media.py` reconstructs saved states, renders frames and generates charts and media.

## Algorithm and Implementation
For each actuated joint, the command is `tau = kp * (q_des - q) - kd * qdot + qfrc_bias`, clipped to the MJCF actuator limits. Diagonal legs FL/RR and FR/RL are offset by pi radians; sinusoidal thigh/calf targets provide a simple open-loop gait. This is a demonstrator controller, not a learned or torque-optimized locomotion policy.

## Experimental Setup and Results
- Unitree Go2 Menagerie model, source revision `526cc497b73413ecd990200b926be9357c6e6b26`, BSD-3-Clause.
- Preserved baseline: 12 s simulated time, 2 ms physics step, 50 Hz telemetry, 600 samples, seed 7; CPU native MuJoCo physics on the GMU workstation. It advanced 1.787 m in X and ended at yaw −0.498 rad.
- Selected short-turn run: 12 s simulated, 2 ms physics step, 50 Hz telemetry, seed parameter 17 (unused) on local Ubuntu CPU. It advanced 2.051 m, completed a +0.203 rad yaw pulse over 0.4 s, stayed above 0.2496 m base height, and remained under 0.230 rad absolute roll.
- The original 3.36 s high-amplitude turn pulse tipped the model. A separately recorded 0.4 s hip-offset pulse at turn-polarity scale −3 passed the documented upright screen and produced +0.203 rad yaw change during the commanded +0.38 rad/s turn segment. The 12 s run advanced 2.051 m in X, stayed above 0.249 m base height and remained within 0.230 rad absolute roll. A second start phase also produced +0.202 rad while upright. A third timing trial still turned positive but produced a smaller +0.046 rad pulse and later yaw drift, showing that this open-loop controller is phase-sensitive.

## Limitations
The gait is hand-authored and open-loop at the task level, with joint PD feedback only. The successful turn is a short, timed pulse, not sustained closed-loop yaw-rate tracking; the longer turn trial tipped. There is no foot-placement feedback, terrain adaptation, state estimator, disturbance recovery, or stochastic multi-seed study (the controller currently does not use its seed). The demo replays recorded states from MuJoCo's native offscreen renderer: 12 seconds of simulated motion are encoded as a 20-second 30 FPS video, not a live screen capture.

### Follow-up yaw calibration (not a successful turn demo)
The earlier six isolated CPU runs changed only the signed hip-offset scale and preserved the original `gmu-cpu-01` baseline; larger, 3.36 s pulses toppled the model or turned the wrong way. A new short-pulse experiment added `src/run_gait_shortturn.py`, which limits the −3 scale pulse to 0.4 s. At start times 3.6 s and 5.04 s, the measured turn-phase yaw changes were +0.202 and +0.203 rad; both full 12 s runs passed the 0.20 m / 0.8 rad upright screening limits. The 6.6 s timing case produced only +0.046 rad during the turn and then drifted back during forward gait. These trials demonstrate a basic stable turn maneuver but not robust or sustained heading control. All raw CSVs remain under `results/`; `src/plot_shortturn.py` builds the comparison chart from those recordings.

## Reproduction
Use a project virtual environment and install `requirements.txt`. Run:

```bash
python src/run_gait.py --run-dir results/new-run-01 --duration 12 --sample-hz 50 --seed 7
python src/render_media.py --run-dir results/new-run-01 --media-dir media/new-run-01
python src/run_gait_shortturn.py --run-dir results/new-shortturn --duration 12 --sample-hz 50 --seed 17 --turn-start-s 5.04 --turn-duration-s 0.4 --turn-scale -3
python src/render_media_shortturn.py --run-dir results/new-shortturn --media-dir media/new-shortturn
```

Reproduce the separate polarity sweep with `src/run_gait_calibrated.py --run-dir results/new-unique-run --duration 12 --sample-hz 50 --seed 7 --turn-polarity -1`, using another new run directory for every trial. Reproduce the short pulse with `src/run_gait_shortturn.py --run-dir results/new-unique-shortturn --duration 12 --sample-hz 50 --seed 17 --turn-polarity -3 --turn-start-s 5.04 --turn-duration-s 0.4` and render its saved states with `src/render_media_shortturn.py --run-dir results/new-unique-shortturn --media-dir media/new-unique-shortturn`.

The run directory must be new; existing results are preserved. Model assets are in `assets/mujoco_menagerie/unitree_go2/`.

## References and Attribution
- MuJoCo Menagerie Unitree Go2 model: https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2
- Model repository revision and license are recorded in `results/gmu-cpu-01/metrics.json` and the included model license.

## Attribution
The Go2 geometry and MJCF originate from MuJoCo Menagerie. The gait target generator, PD loop, telemetry schema, plotting, and media generation in this project are custom implementation. No pretrained policy is used.
