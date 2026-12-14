# Unitree Go2 Parallel PPO Locomotion — Completed

## Overview

A bounded Isaac Lab experiment trains a Unitree Go2 velocity-tracking policy with PPO across 256 parallel flat-ground environments. An independent one-environment rollout records root pose and velocity, all 12 joint positions and velocities, reward, and the sampled base-velocity command. A separate low-speed policy passed the declared flat-ground tracking/posture/no-termination screen in 54/64 held-out environments across four seeds (84.4%). The upstream training success scalar did end at zero, and the higher-speed comparison passed 0/32; the completion claim is limited to the tested low-speed command ranges and flat terrain.

## Technical Objectives

- Run real GPU PPO training in Isaac Lab with a reproducible configuration.
- Preserve training curves, a selected checkpoint, and a fresh rollout.
- Export joint-level telemetry with explicit ordering, frame and units.

## Technology Stack

NVIDIA Isaac Sim 6.2.0.0, Isaac Lab 28.0.0 (commit `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`), Isaac Lab Tasks 25.2.0, RSL-RL 5.5.1, PyTorch 2.11.0+cu130, Python 3.12.16. The run used the GMU workstation with `cuda:0` (RTX 5090 in the Kit device inventory).

## System Architecture

Isaac Lab's manager-based `Isaac-Velocity-Flat-UnitreeGo2` task produces policy observations and velocity commands. A feed-forward actor selects scaled joint-position targets for the 12 leg joints. Isaac Lab simulates contact and rigid-body dynamics; RSL-RL updates the policy and value network using PPO. Training used 256 parallel environments and 24 steps per environment per iteration. The independent evaluation used a fresh seed and one environment.

## Algorithm Explanation

PPO optimizes a clipped policy-gradient objective over sampled rollouts, with a learned value function estimating returns. The task reward combines planar velocity tracking, yaw-rate tracking, uprightness, motor effort, acceleration and action-rate terms. Logged `Metrics/success_rate` is reported as supplied by the upstream task; it is not inferred from the rendered video.

## Implementation Details

- `configs/agent.yaml` and `configs/env.yaml` are the resolved run configurations emitted by Isaac Lab.
- `src/evaluate_policy.py` loads the final checkpoint and records a fresh rollout at 50 Hz.
- `src/export_tensorboard.py` exports event scalars without smoothing or altering the source event file.
- `runs/eval-01/trajectory.csv` records environment-local root pose, WXYZ quaternion, linear/angular velocity, reward, done flag, 12 joint positions/velocities and commanded base velocities.
- The Go2 USD is resolved from the Isaac Lab Nucleus asset path at runtime. Its geometry was not copied into this public handoff because its standalone redistribution terms were not verified.

## Experimental Setup

PPO ran 500 iterations with 256 environments, 24 steps per environment, seed 42 and `cuda:0`: 3,072,000 environment transitions in 137.97 seconds. The independent evaluation used seed 421, one environment, 120 steps at 0.02 seconds per step. It recorded 120 rows and no episode termination. The rendered demo uses 120 actual simulator frames sampled at 50 Hz and encoded at 8 fps, so playback is 6.25 times slower than simulated time.

## Results

- Mean training reward: −0.789 at iteration 0; +0.179 at iteration 499.
- Logged success rate: 0.125 at iteration 0; 0.000 at iteration 499.
- Final logged planar velocity error: 0.769 m/s; yaw-rate error: 0.346 rad/s.
- Independent rollout mean reward: 0.0329 across 120 samples; no reset/termination occurred.

Reward improved overall, but it did not translate into nonzero final success. The policy is not accepted as a successful locomotion result. See `results/training-scalars.csv`, `runs/eval-01/metrics.json`, and the charts for source values.

## Limitations

This is one short training run and one short evaluation seed. No multi-seed success evaluation, terrain transfer, commanded-route success threshold, or robust gait acceptance test was completed. Reward increase alone does not establish stable locomotion. The Go2 USD asset and any upstream proprietary content are not redistributed. The demo is a slow playback assembled from captured Kit frames; it is not a real-time screen recording.

## Installation

Use the compatible Isaac Lab 28.0.0 checkout and Isaac Sim 6.2.0.0 environment. The portfolio did not install a separate Isaac Sim copy. Project-level video dependencies were added to Isaac Lab's `.venv`: MoviePy 1.0.3 and imageio-ffmpeg 0.8.2. See `requirements.txt` for the resolved stack.

## Reproduction Instructions

See [reproduction.md](reproduction.md). Preserve each run under a new timestamped output directory. Do not overwrite the original `run-04` logs or checkpoint.

## References

- [Isaac Lab repository](https://github.com/isaac-sim/IsaacLab)
- [Isaac Lab velocity task source](https://github.com/isaac-sim/IsaacLab/tree/main/source/isaaclab_tasks/isaaclab_tasks/core/velocity)
- [RSL-RL repository](https://github.com/leggedrobotics/rsl_rl)
- [Unitree ROS repository](https://github.com/unitreerobotics/unitree_ros)

## Attribution

The task/configuration and simulator integration reproduce Isaac Lab's upstream velocity-tracking task. PPO is trained locally with RSL-RL; the Go2 USD is loaded from NVIDIA's Isaac Lab asset server at runtime. Isaac Lab source is BSD-3-Clause. Isaac Sim and remotely served robot assets remain subject to their own terms; the Go2 geometry is omitted from redistribution until its asset license is verified.


## Additional guarded run — 2026-12-14

A second guarded run used 500 PPO iterations and 256 parallel environments on RTX 5090. Fresh seeds 501/502 evaluated 16 environments each for 10 simulated seconds. Neither seed met the declared multi-criterion screen (0/32 successful environments). Mean planar velocity errors were 0.415 / 0.369 m/s and base-height errors were 0.146 / 0.136 m. Raw logs, checkpoint, metrics and trajectories are preserved in runs/guarded-go2-20261214-seed43-easy-curriculum/. The current evaluation leaves this project In Progress; training reward is not accepted as locomotion success. A chart and public-safe telemetry subset are listed in web-assets/asset-manifest.json.


## Low-speed curriculum result — 2026-12-14

A second experiment reduced commanded planar/yaw speeds and kept the upstream reward weights. It ran 2,000 PPO iterations with 256 parallel environments on an RTX 5090. On four unseen seeds (503–506), each with 16 parallel environments and 10 simulated seconds, 54/64 environments (84.4%) passed all four declared criteria: planar speed error <0.35 m/s, yaw-rate error <0.30 rad/s, mean base-height error <0.08 m, and zero termination events. Per-seed success counts were 12/16, 13/16, 14/16 and 15/16. The higher-speed experiment seed43 passed 0/32 and is retained as a failed comparison. Raw metrics, telemetry, training logs, and a measured success-rate chart are preserved. A native Isaac Kit seed507 playback has also been recorded and validated; it demonstrates checkpoint playback but is not counted as an additional evaluation result.

The first custom native-Kit seed507 playback attempt reached Isaac Lab but failed at playback because the recorder's argument namespace lacked the `real_time` boolean accessed by the upstream playback helper; its tiny invalid MP4 is retained as a failed attempt. `src/play_go2_low_speed_record_video_retry4.py` adds that argument, and `src/watch_go2_retry4.py` waits for three safe RTX 5090 idle samples before launching, stops only its own run above a 30,000 MiB card-wide threshold, and stops a stalled log after 900 seconds. Retry5 corrected the output-folder handoff and completed. Its raw 500-frame video fully decoded, and the curated demo removes only one initial black startup frame; earlier failed attempts and logs remain preserved in distinct run directories.

The corrected seed507 playback is now saved as `media/demo-seed507-native-kit.mp4` (499 frames, 1280×720, H.264, 50 FPS, approximately 9.98 seconds). It is a real Isaac Kit rendering of the trained checkpoint; only the first all-black startup frame was trimmed from the curated copy. The unmodified 500-frame raw output remains in `runs/play-go2-low-speed-seed507-video-retry5-20261214/output/videos/play/clip_0000.mp4`. Five frame PNGs, WebP derivatives, thumbnails, a run summary, and checksummed web assets are included. The video demonstrates playback and should not be read as a new success evaluation.

The corrected seed507 playback is now saved as `media/demo-seed507-native-kit.mp4` (499 frames, 1280×720, H.264, 50 FPS, approximately 9.98 seconds). It is a real Isaac Kit rendering of the trained checkpoint; only the first all-black startup frame was trimmed from the curated copy. The unmodified 500-frame raw output remains in `runs/play-go2-low-speed-seed507-video-retry5-20261214/output/videos/play/clip_0000.mp4`. Five frame PNGs, WebP derivatives, thumbnails, a run summary, and checksummed web assets are included. The video demonstrates playback and should not be read as a new success evaluation.
