# Isaac Sim & Isaac Lab — Project Report

**Evidence in this category:** 2 project(s), 15 embedded screenshot(s), 2 MP4 demo video(s), plus source code, result data, and reproduction notes. A completed evidence package means the stated experiment and its records are present; it does not imply broad generalization or robust real-world performance.

## Skills demonstrated

Isaac Lab vectorized PPO training and held-out policy screening, native Isaac Sim Kit playback, and Replicator synthetic RGB, depth, segmentation, and box annotations.

## Isaac Lab Unitree Go2 Parallel PPO Locomotion

**Execution mode:** Open-source Reproduction / Training from Scratch / Simulation.  
**Software / models:** NVIDIA Isaac Sim 6.2.0.0, Isaac Lab 28.0.0, Isaac Lab Tasks 25.2.0, RSL-RL 5.5.1, PyTorch 2.11.0+cu130, Python 3.12.16.

### What was run

Reproduced the upstream manager-based Unitree Go2 flat velocity task and trained RSL-RL PPO from scratch; ran a separate seeded checkpoint evaluation.

### Results

A 2,000-iteration low-speed Go2 PPO policy passed all four explicit flat-ground tracking and posture checks in 54/64 held-out environments (84.4%). A native Isaac Kit seed507 playback and 10 rendered screenshots are included; the policy is validated only within the tested low-speed scope.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `seed44_low_speed_heldout.successes` | 54/64 |
| `seed44_low_speed_heldout.success_rate_percent` | 84.375 |
| `seed44_low_speed_training.iterations` | 2000 |
| `seed44_low_speed_training.total_environment_transitions` | 12288000 |
| `seed43_higher_speed_heldout.successes` | 0/32 |

**Limitations:** The 84.4% pass rate applies only to the seed44 low-speed flat-ground screen (54/64 held-out environments) and does not establish rough-terrain robustness or real-robot transfer. A separate seed43 higher-speed run passed 0/32. The 500-iteration baseline training success metric ended at 0. The seed507 clip is rendered checkpoint playback, not an additional quantitative evaluation.

### Result charts

![Isaac Lab Unitree Go2 Parallel PPO Locomotion: ppo success rate](parallel-quadruped-rl/media/charts/ppo-success-rate.png)

<sub>ppo success rate</sub>

![Isaac Lab Unitree Go2 Parallel PPO Locomotion: ppo training loss](parallel-quadruped-rl/media/charts/ppo-training-loss.png)

<sub>ppo training loss</sub>

### Screenshots

![Isaac Lab Kit render at the start of the checkpoint 499 evaluation rollout.](parallel-quadruped-rl/media/screenshots/01-go2-sim-step-000.png)

<sub>Isaac Lab Kit render at the start of the checkpoint 499 evaluation rollout.</sub>

![Go2 articulation during the early phase of the independently evaluated rollout.](parallel-quadruped-rl/media/screenshots/02-go2-sim-step-029.png)

<sub>Go2 articulation during the early phase of the independently evaluated rollout.</sub>

### Demo video

[![Open Isaac Lab Unitree Go2 Parallel PPO Locomotion demo video](parallel-quadruped-rl/media/screenshots/01-go2-sim-step-000.png)](parallel-quadruped-rl/media/demo-seed507-native-kit.mp4)

[Open or download the MP4 demo](parallel-quadruped-rl/media/demo-seed507-native-kit.mp4)

**Project files:** [README](parallel-quadruped-rl/README.md) · [Technical notes](parallel-quadruped-rl/technical-notes.md) · [Source code](parallel-quadruped-rl/src) · [Project metadata](parallel-quadruped-rl/project.json) · [Raw metrics](parallel-quadruped-rl/metrics.json).

## Isaac Sim Synthetic Data Generation

**Execution mode:** Custom Implementation / Simulation.  
**Software / models:** NVIDIA Isaac Sim 6.2.0.0, Isaac Replicator, NumPy, Pillow, FFmpeg.

### What was run

A seeded scene generator varies three object poses, backdrop color and dome illumination. Replicator captures the synchronized RGB and annotation modalities into a fresh run directory.  ## Algorithm Explanation  The script uses a seeded Python random generator. Each capture samples backdrop RGB, dome light color and intensity, each object's planar position and yaw, then calls `rep.orchestrator.step`. The `BasicWriter` writes the render product and annotators. The output is a procedural randomized dataset, not learned data and not a camera-domain validation study.  ## Implementation Details  - Scene:… See the project README for details.

### Results

Generated 12 randomized Isaac Sim Replicator samples with RGB, depth, colorized semantic masks and tight 2D boxes for three object classes.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `frames` | 12 |
| `rgb_nonconstant_frames` | 12 |
| `frames_with_finite_positive_depth` | 12 |
| `frames_with_tight_2d_boxes` | 12 |
| `annotated_instances` | 36 |
| `seed` | 117 |

**Limitations:** Only three simple geometric primitives and one camera/viewpoint are used. There are 12 samples, no train/validation split, no occlusion or material/domain randomization study, and no downstream detector training. Treat the depth visualization palette as a display transform; use the original float32 arrays for measurement. RGB is verified in the accepted `gmu-04-pathtrace` run; earlier runs with zero-valued RGB are preserved but excluded from metrics.

### Screenshots

![Display color map derived from the saved float32 distance-to-camera depth array.](synthetic-data/media/screenshots/04-depth-map.png)

<sub>Display color map derived from the saved float32 distance-to-camera depth array.</sub>

![Actual Replicator RGB render of the randomized cube, sphere and cylinder scene.](synthetic-data/media/screenshots/01-rgb-scene.png)

<sub>Actual Replicator RGB render of the randomized cube, sphere and cylinder scene.</sub>

### Demo video

[![Open Isaac Sim Synthetic Data Generation demo video](synthetic-data/media/screenshots/04-depth-map.png)](synthetic-data/media/demo.mp4)

[Open or download the MP4 demo](synthetic-data/media/demo.mp4)

**Project files:** [README](synthetic-data/README.md) · [Technical notes](synthetic-data/technical-notes.md) · [Source code](synthetic-data/src) · [Project metadata](synthetic-data/project.json) · [Raw metrics](synthetic-data/metrics.json).

---

Results are tied to the stated implementation mode and test scope. Simulation, public-dataset replay, pretrained inference, fine-tuning, and training from scratch are distinct claims; use the project documentation and source records to interpret each one.
