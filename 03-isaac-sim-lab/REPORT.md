# Isaac Sim & Isaac Lab — Category Report

**Evidence package:** 2 completed project(s), 15 indexed screenshot(s), and 2 representative demo video(s). Completion means the source, results, documentation, and evidence were collected for the stated scope; it does not mean every learned policy achieved robust performance.

## Demonstrated capabilities

Isaac Lab vectorized PPO training and held-out policy screening, Isaac Sim Kit playback, and Replicator synthetic RGB, depth, segmentation, and box annotation.

## Project records

### Isaac Lab Unitree Go2 Parallel PPO Locomotion

- **Execution mode:** Open-source Reproduction / Training from Scratch / Simulation.
- **Technologies:** NVIDIA Isaac Sim 6.2.0.0, Isaac Lab 28.0.0, Isaac Lab Tasks 25.2.0, RSL-RL 5.5.1, PyTorch 2.11.0+cu130, Python 3.12.16.
- **Implementation:** Reproduced the upstream manager-based Unitree Go2 flat velocity task and trained RSL-RL PPO from scratch; ran a separate seeded checkpoint evaluation.
- **Measured result:** A 2,000-iteration low-speed Go2 PPO policy passed all four explicit flat-ground tracking and posture checks in 54/64 held-out environments (84.4%). A native Isaac Kit seed507 playback and 10 rendered screenshots are included; the policy is validated only within the tested low-speed scope.
- **Limitations:** One bounded training seed and a single short evaluation seed. Training success_rate ended at zero; no multi-seed robustness or predefined gait acceptance evaluation was completed. Reward improvement alone does not establish successful locomotion. Demo is rendered Kit output assembled at 8 fps from 50 Hz simulation samples (6.25× slow playback). Go2 USD geometry is not redistributed. The 2026-12-14 guarded seed43 run also produced 0/32 environments meeting the declared velocity, posture and no-termination screen. The 84.4% held-out pass rate is limited to the specific flat-ground, low-speed command distribution and 10 s simulations; it is not evidence of rough-terrain robustness or real-robot transfer. The seed507 video is a 10-second rollout and demonstrates playback only; it is not an additional measured locomotion evaluation.
- **Evidence:** [README](parallel-quadruped-rl/README.md) · [Technical notes](parallel-quadruped-rl/technical-notes.md) · [Source code](parallel-quadruped-rl/src) · [Metadata](parallel-quadruped-rl/project.json) · [Metrics](parallel-quadruped-rl/metrics.json) · [Demo video](parallel-quadruped-rl/media/demo-seed507-native-kit.mp4) · [Screenshots](parallel-quadruped-rl/media/screenshots/).

### Isaac Sim Synthetic Data Generation

- **Execution mode:** Custom Implementation / Simulation.
- **Technologies:** NVIDIA Isaac Sim 6.2.0.0, Isaac Replicator, NumPy, Pillow, FFmpeg.
- **Implementation:** A seeded scene generator varies three object poses, backdrop color and dome illumination. Replicator captures the synchronized RGB and annotation modalities into a fresh run directory.

## Algorithm Explanation

The script uses a seeded Python random generator. Each capture samples backdrop RGB, dome light color and intensity, each object's planar position and yaw, then calls `rep.orchestrator.step`. The `BasicWriter` writes the render product and annotators. The output is a procedural randomized dataset, not… See the full project README and technical notes.
- **Measured result:** Generated 12 randomized Isaac Sim Replicator samples with RGB, depth, colorized semantic masks and tight 2D boxes for three object classes.
- **Limitations:** Only three simple geometric primitives and one camera/viewpoint are used. There are 12 samples, no train/validation split, no occlusion or material/domain randomization study, and no downstream detector training. Treat the depth visualization palette as a display transform; use the original float32 arrays for measurement. RGB is verified in the accepted `gmu-04-pathtrace` run; earlier runs with zero-valued RGB are preserved but excluded from metrics.
- **Evidence:** [README](synthetic-data/README.md) · [Technical notes](synthetic-data/technical-notes.md) · [Source code](synthetic-data/src) · [Metadata](synthetic-data/project.json) · [Metrics](synthetic-data/metrics.json) · [Demo video](synthetic-data/media/demo.mp4) · [Screenshots](synthetic-data/media/screenshots/).

## Reproduction and interpretation

Use the linked project README and `reproduction.md` for the exact commands and pinned dependencies. The project metadata records execution mode, environment, sources, and licensing notes. Pretrained inference, fine-tuning, open-source reproduction, and custom implementation are labeled separately; do not infer real-hardware validation from simulation results.
