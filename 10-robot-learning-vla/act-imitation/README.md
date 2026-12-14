# ACT Imitation Learning on PushT

**Portfolio status: Completed as a reproducible ACT training and simulation-evaluation demonstration.** Two runtime-asserted 20-state comparisons recorded 10/40 successes for seed53 and 11/40 for seed58. The policy can complete PushT in simulation but remains unreliable; broad generalization is not established. See the final seed58 review at the end of this README.

## Overview

This project trains an Action Chunking with Transformers (ACT) visuomotor policy on the public LeRobot PushT demonstration dataset. The 100,000-step checkpoint resumes from a 90,000-step checkpoint; its final 10,000 optimizer steps ran on CPU on the GMU workstation. The saved policy was evaluated in a headless Gymnasium PushT simulation on 40 episodes across seeds 1000–1004 and succeeded in one episode. This is a simulation and public-dataset reproduction; it is not real-robot data or a deployment claim.

## Technical Objectives

- Load and inspect the versioned PushT demonstration dataset.
- Train an ACT policy with logged, bounded GPU use.
- Evaluate a saved checkpoint on separately seeded simulator episodes.
- Preserve raw runs, checkpoints, evaluation clips, metrics, and reproducible configuration.

## Technology Stack

Python 3.12; PyTorch 2.10.0+cu128; torchvision 0.25.0+cu128; LeRobot 0.4.4; Gymnasium; gym-pusht; Pymunk; CUDA 12.8; RTX 3090.

## System Architecture

The v3.0 LeRobot dataset supplies image observations, 2D agent state, and 2D actions. ACT uses a ResNet-18 image backbone initialized from torchvision ImageNet weights and trains the visuomotor policy on the demonstration frames. The trained checkpoint is loaded into LeRobot's PushT environment runner for eight held-out episodes on each of five seeds; episode videos and aggregate metrics are written under `runs/`. A separate 161-frame CSV and three camera samples export one public dataset episode; those state/action pairs are source demonstrations, not actions produced by this trained policy.

## Algorithm Explanation

ACT predicts a short chunk of future actions from the current visual observation and robot state. Its conditional VAE training objective encourages coherent action sequences, while temporal ensembling can smooth action chunks during execution. The policy is behavior cloning: it minimizes supervised action reconstruction error on expert demonstrations; it does not receive online rewards during training.

## Implementation Details

- Source commands: `src/train.sh`, `src/train_long.sh`, `src/train_50k.sh`, `src/resume_100k_cpu.sh`, `src/evaluate.sh`, `src/evaluate_cpu.sh`, `src/export_demo_episode.py`, `src/create_100k_evidence.py`, `src/build_metadata.py`, and `src/gpu_guard.sh`.
- Dataset: `lerobot/pusht`, tag `v3.0`, immutable commit `b1c3ecbae7f244acc039a3dbc255a00dad1372b9`.
- Training uses batch size 16, seed 42, no W&B upload, and a 20 GiB total-memory ceiling on physical GPU 1 (RTX 3090).
- The 1,000-step pilot and separate 20,000-step run are retained as baselines. The 100,000-step continuation resumes from 90,000 steps and runs the final 10,000 steps on CPU; it preserves the prior checkpoints and logs.
- The evaluation uses eight episodes with seed 1000 and records simulator video. Evaluation is separate from the training loss.

## Experimental Setup

See `configs/train.json`, `configs/constraints.txt`, and `reproduction.md`. The project venv is isolated on the workstation. The small public dataset is cached under `.cache/`; the full Python environment and large ImageNet backbone cache are not part of the web export.

## Results

The 1,000-step pilot completed in about 35 seconds with final training loss 1.515. Its independent eight-episode evaluation averaged 13.881 sum reward and 0/8 successful episodes. A separate 20,000-step run completed in 12 minutes 8 seconds; its eight-episode evaluation averaged 30.221 sum reward and also scored 0/8 success. The 100,000-step checkpoint scored 1/8 successes (12.5%) on eight held-out episodes at seed 1000; mean sum reward was 34.961 and mean maximum normalized reward was 0.473. The 90,000-step checkpoint scored 0/8 on the same evaluation seed (mean sum reward 28.824; mean maximum reward 0.410). One successful episode is evidence that the trained policy can complete the task in simulation, but eight episodes are too few to claim reliable performance. Full metrics and videos are preserved in `runs/eval-act-100k-cpu-01/`.

## Latest Run and Media

`media/demo-100k-eval-40episodes-v2.mp4` is the saved seed 1000, episode 0 rollout from the actual Gymnasium evaluation, re-encoded with a summary of the pooled 40-episode result. The source simulation records at 10 Hz; frames are repeated to produce 30 fps H.264. The video is not time-compressed. The PNG/WebP evidence cards are visualizations derived from the real rollout videos, evaluator JSON, and training log, rather than native GUI screenshots.

## Limitations

The experiment uses a compact public simulation dataset, a limited training budget, and a pretrained ImageNet ResNet-18 visual backbone. Results depend on simulator seeding and the selected checkpoint. There is no real hardware transfer, no domain randomization study, and no claim of generalization beyond PushT. The 1k baseline did not complete the task in any of its eight test episodes.

## Installation

Create a project-local Python 3.12 environment. Install `requirements.txt` using the CUDA 12.8 PyTorch index first, then install the remaining pinned LeRobot dependencies with `configs/constraints.txt` so the CUDA build is retained. The scripts assume the official PushT dataset snapshot is cached in the project-local Hugging Face cache.

## Reproduction Instructions

See `reproduction.md`. `src/train.sh` reproduces the 1,000-step baseline, `src/train_long.sh` the separate 20,000-step run, and `src/train_50k.sh` the separate 50,000-step run. `src/resume_100k_cpu.sh` records the final CPU continuation command. The 100k evaluation uses `src/evaluate_cpu.sh`. `src/evaluate.sh CHECKPOINT NEW_OUTPUT_DIR` evaluates a checkpoint and writes video and `eval_info.json`. Scripts refuse to reuse existing run directories and apply the GPU memory guard.

## References

- LeRobot v0.4.4: https://github.com/huggingface/lerobot/tree/v0.4.4
- PushT dataset: https://huggingface.co/datasets/lerobot/pusht/tree/v3.0
- ACT paper: https://arxiv.org/abs/2304.13705
- Gymnasium: https://gymnasium.farama.org/

## Attribution

LeRobot is licensed under Apache-2.0. The `lerobot/pusht` dataset is distributed under MIT terms in its dataset card. PyTorch and torchvision are BSD-style licensed. The project uses an ImageNet-pretrained torchvision ResNet-18 visual backbone; the backbone weights are downloaded by torchvision and are not included in the web export. Refer to `sources.md` for exact version and license details.

### 105k guarded continuation

A 5,000-step continuation from the saved 100k checkpoint ran on physical RTX 3090 index 1 with batch size 8 and a 20,000 MiB total-card watchdog. Logged loss ended at 0.058. On the same 40 held-out PushT episodes (seeds 1000–1004), this checkpoint achieved 0/40 successes, mean sum reward 27.356 and mean maximum reward 0.380, versus 1/40, 41.441 and 0.422 for the 100k checkpoint. The later checkpoint did not improve task performance; the 100k checkpoint remains the selected baseline and the project stays In Progress. See `runs/eval-act-105k-batch8-multiseed.json` and `media/charts/act-checkpoint-comparison.png`.


### 105k fresh-optimizer color-augmentation run

A guarded 5,000-step ACT fine-tune initialized from the 100k policy weights ran on the RTX 3090 (physical index 1), with a fresh AdamW optimizer (learning rate 5e-6), batch size 8, seed 43, and color-only brightness/contrast/saturation/hue jitter. Training finished in 146 seconds with final logged loss 0.057; the 20,000 MiB watchdog did not trigger. The five-checkpoint run and raw logs are retained under `runs/act-105k-fresh-coloraug-3090-guarded-01/` and `logs/`.

On 40 CPU-evaluated PushT episodes across seeds 1000–1004, it succeeded 4 times (10%), with mean cumulative reward 35.191 and mean maximum normalized coverage 0.44465. Against the 100k checkpoint, success rate and maximum coverage were higher, while cumulative reward was lower (100k: 1/40, 41.441, 0.422). Against the prior 105k batch-8 continuation, all three aggregate metrics improved (prior: 0/40, 27.356, 0.37993). This is mixed evidence from one training seed; optimizer reset, learning rate, and augmentation changed together, so their individual effects are unknown. The 100k checkpoint remains the best choice if cumulative reward is the selection metric. See `results/act-105k-fresh-coloraug-3090-guarded-01/metrics.json` and the per-seed evaluation files.


### Independent 5k fine-tune (training seed 44)

A second 5,000-step run initialized from the same 100k ACT checkpoint used by training seed 43. It used a fresh AdamW optimizer, learning rate 5e-6, color-only image jitter, batch size 2, and the local RTX 4060 Laptop GPU. PyAV decoded the pinned PushT dataset. The run finished in 200 seconds with final logged loss 0.072 under a 7,000 MiB GPU-memory watchdog.

On the same five held-out simulator seeds (1000–1004), eight episodes each, the seed-44 policy achieved 0/40 successes, mean cumulative reward 54.164, and mean maximum coverage reward 0.58033. Seed 43 had 4/40 successes, mean cumulative reward 35.191, and mean maximum coverage reward 0.44465. The seed-44 run improved both partial-reward aggregates but completed no episodes; this is a tradeoff, not an across-the-board improvement. Raw evaluations and logs remain under `runs/`; summary and comparison plot are `results/act-105k-fresh-coloraug-seed44-4060-guarded-02/metrics.json` and `media/charts/act-seed43-vs-seed44-coloraug.png`. The project stays In Progress.

### Generalization on five additional simulator seeds

To distinguish the earlier comparison seeds from a new held-out set, both 5k fine-tune checkpoints were evaluated on seeds 1005–1009, eight CPU episodes each. Neither checkpoint succeeded on the 40 new episodes. Across all ten evaluation seeds (80 episodes per checkpoint), seed 43 achieved 4/80 successes, mean cumulative reward 30.389 and mean maximum coverage 0.3840; seed 44 achieved 0/80, mean cumulative reward 50.688 and mean maximum coverage 0.5424. The new-seed and original-seed outcomes are retained separately in `results/act-generalization-10seeds/metrics.json`. Seed 44 has stronger partial-reward metrics, while seed 43 has four successful episodes; these results do not support a reliability claim. The 10-seed comparison is shown in `media/charts/act-10seeds-generalization.png`.


## Inference-Time Temporal-Ensembling Follow-Up

To test whether smoothing action chunks helps the two independent fine-tunes, both checkpoints were evaluated with LeRobot ACT temporal ensembling (coefficient 0.01, `n_action_steps=1`) on five new PushT seeds (1005–1009), eight episodes per seed, on CPU. This was an inference-only change; no weights changed. Training seed 43 scored 0/40 (mean cumulative reward 18.754; mean maximum coverage 0.2983) and seed 44 scored 0/40 (24.590; 0.3212). On the same paired seeds without temporal ensembling, they scored 0/40 with means 25.587/0.3233 and 47.212/0.5045, respectively. Thus action smoothing did not improve success or the partial metrics in this test. All 80 H.264 rollout files decoded as 300 frames at 10 fps, 384×384. Raw outputs are under `runs/eval-act-te001-*`; the aggregate is `results/act-temporal-ensemble-10seeds/metrics.json`. The project remains In Progress.


## No-Augmentation Training Ablation

A third independent 5,000-step fine-tune started from the same 100k checkpoint with a fresh AdamW optimizer (seed 45, batch size 2, learning rate 5e-6) and disabled dataset image transforms. It ran on the local RTX 4060 Laptop GPU for about 198 s and finished with logged loss 0.059. On eight CPU-evaluated episodes for each seed 1000–1009, it succeeded in 3/80 episodes (3.75%), mean cumulative reward 33.740 and mean maximum coverage 0.3809. Each of seeds 1000, 1001, and 1002 produced one success; seeds 1003–1009 produced none. On the same ten seeds, color-jitter seed 43 achieved 4/80 successes (30.389 mean cumulative reward; 0.3840 coverage) and seed 44 achieved 0/80 (50.688; 0.5424). These three runs are individual training seeds, so they do not establish a causal effect of augmentation or reliable task completion. The 80 saved videos were fully decoded: 77 unsuccessful episodes have 300 frames, and 3 terminal-success episodes have 168 frames. `media/demo-noaug-seed45-three-successes.mp4` concatenates those three real successful episodes at their original 10 Hz (50.4 s); it has no speed change or synthesized motion. See `results/act-noaug-generalization-10seeds/metrics.json` and `results/act-noaug-seed45-4060-guarded-03/metrics.json`.


## Workstation follow-up, 2026-12-12

On the GMU RTX 3090, a fresh 5,000-step run from the 105k checkpoint was trained with batch 8 and an explicitly verified constant learning rate of 2e-6 (LeRobot training preset disabled). It used seed 48 and ended at logged loss 0.050. A paired CPU evaluation of eight episodes for each seed argument 1000-1004 scored 0/40 success; mean seed-group cumulative reward was 38.136 and mean maximum coverage reward was 0.4737. The 105k baseline scored 4/40. This follow-up had higher partial coverage but no successful task completion, so ACT remains In Progress. See `results/act-110k-workstation-followup-summary.json`. The final step-5,000 checkpoint, ten evaluation run folders, logs, configs and launchers are now synced locally; all 146 transferred files passed SHA-256 comparison. Intermediate checkpoints remain on the workstation. See `results/act-110k-workstation-transfer-verification.json`.


## CPU visual audit of failed rollouts, 2026-12-13

A local OpenCV pass decoded 24,000 frames from 80 authentic 384×384 ACT PushT evaluation videos (two checkpoints, 40 episodes each). Color-segmented block centroids approached the median visible-green target centroid to an average minimum distance of 38.0 px (preset-effective 5e-6) and 38.7 px (explicit 2e-6), then ended 122.3 px and 108.6 px away. Both checkpoints remained 0/40 successful. This suggests late rollout drift or inability to maintain placement; it is not simulator ground truth or a proven root cause. Detection rates exceeded 97.3% for every tracked visual feature. See `results/act-110k-visual-failure-analysis-20261213/` and the chart in `media/charts/`.


## Inference Action-Horizon Validation (2026-12-13)

The explicit 2e-6 ACT checkpoint was evaluated on 12 paired held-out PushT seed arguments (1011–1022), five episodes per seed and horizon, on workstation CPU. `n_action_steps=100` achieved 0/60 successes; `n_action_steps=25` achieved 13/60 (21.7%). Full raw relative-path eval_info.json files, per-run CSV, aggregate JSON, and data-derived chart are preserved in results/act-action-horizon-validation-20261213/. This inference-time result needs broader validation and does not establish the failure mechanism.


## Three-Horizon Follow-up (2026-12-13)

On the four matched simulator seed arguments 1019–1022 (five episodes each), the same checkpoint was compared at 100, 25, and 50 action steps. The 25-step setting achieved 4/20 successes, while both 50 and 100 steps achieved 0/20. Mean maximum coverage reward was 0.578, 0.528, and 0.287 respectively. The 50-step CPU evaluation ran locally because the workstation hostname was temporarily unresolvable; all settings used CPU inference. The comparison is a small matched subset and does not establish generalization. Raw run outputs and the data-derived chart are under `results/act-action-horizon50-followup-20261213/`.


### Independent action-horizon validation4 (2026-12-13)

The explicit 2e-6 ACT checkpoint was evaluated on CPU for 5 episodes each on new seed arguments 1023–1026. `n_action_steps=100` scored 0/20, mean cumulative reward 36.854 (sample SD 31.052), and mean maximum coverage 0.4074. `n_action_steps=25` scored 0/20, 90.172 (SD 37.450), and 0.7096. First-frame audit found only 4/20 near matches under pixel MAE <0.05; this is not a fully paired comparison. All 40 H.264 clips decoded fully (384×384, 10 fps, 300 frames). The policy checkpoint was not modified. Raw metrics, chart, contact sheet, and rollout clips are preserved under `results/act-action-horizon-validation4/`, `media/`, and `web-assets/videos/act-action-horizon-validation4/`. The project remains In Progress.


### Fixed-state action-horizon follow-up (2026-12-13)

The same ACT checkpoint was evaluated on sequential, runtime-asserted PushT resets with zero block angle. Across 15 fixed states tested at both action horizons, `n_action_steps=25` succeeded in 5/15 while 100 steps succeeded in 0/15. On 25 additional states evaluated only at 25 steps, it succeeded in 7/25. Overall, 25 steps achieved 12/40 (30%) across 40 fixed-state episodes. Results remain exploratory; the 100-step baseline is not available on the 25 horizon-only state block. A final 20-episode batch has metrics for all episodes, but LeRobot recorded only the first 10 videos by default. See `results/act-action-horizon-validation-report-20261213-03/summary.json`, the aggregate chart, and the actual rollout frame sheet. The policy checkpoint was not modified; the project remains In Progress.


### Independent seed 46 fine-tune and fixed-state evaluation

A fresh AdamW optimizer fine-tuned the 100k ACT checkpoint for 5,000 steps using the existing color-jitter recipe (seed 46, batch 2, learning rate 5e-6) on the local RTX 4060 Laptop GPU. Final logged loss was 0.065; runtime was 222 s. Evaluation used 20 asserted PushT reset states and `n_action_steps=25`: 7/20 success, mean cumulative reward 80.739 and mean maximum coverage 0.8329. On the same states and same RTX 4060, the unchanged 100k base checkpoint scored 5/20, mean cumulative reward 113.836 and coverage 0.8469. Seed46 had a higher success count but lower reward aggregates; this small fixed-state result is mixed and does not establish generalization. Ten captured H.264 clips decoded fully; the evaluator records only the first ten by default.


### Seed 47: 80% demonstration subset

A deterministic episode-level split selected 164 of the 206 pinned PushT demonstrations for training and held 42 aside. A fresh-optimizer 5,000-step color-jitter fine-tune (seed47, batch2, learning rate 5e-6) ran on the local RTX 4060 in 228 s; final logged loss was 0.062. On the same twenty asserted simulation states as the 100k base and full-data seed46 runs, all evaluated on the RTX 4060 at 25 action steps, it achieved 5/20 successes, mean reward 103.800 and mean maximum coverage 0.8598. Base was 5/20 (113.836, 0.8469); seed46 was 7/20 (80.739, 0.8329). The evidence is mixed and does not show an advantage from the subset. The held-out demonstration episodes were not used to claim a supervised held-out loss result.


### GMU RTX 3090: seed48 data-subset fine-tune

A deterministic episode split selected 164/206 pinned PushT demonstrations for training and held 42 episodes aside. A fresh AdamW optimizer fine-tuned the 100k base ACT checkpoint for 5,000 steps with seed48, batch2, learning rate 5e-6 and color jitter on a GMU RTX 3090. The training loop took 150 s; final loss was 0.067. A 20,000 MiB card cap and 30,000 MiB combined-GPU guard remained untriggered. On the same twenty asserted reset states at a 25-step horizon, the seed48 policy and unchanged 100k base each completed 5/20 episodes on the same RTX 3090. Mean cumulative reward / maximum coverage were 86.993 / 0.83924 for seed48 and 88.055 / 0.83249 for base. This is mixed, small-sample evidence and does not establish reliable improvement or generalization. Ten videos per checkpoint were fully decoded. The fine-tuned weights remain on the workstation and are not part of the web export.


### Seed49: full-data replication on local RTX 4060 (2026-12-13)

From the unchanged 100k-step ACT checkpoint, seed49 trained for 5,000 steps on all 206 PushT v3.0 demonstrations (batch 2, AdamW 5e-6, ColorJitter up to three transforms). Training took 196 seconds; final loss was 0.064. On the same 20 independently sampled, runtime-asserted fixed states used for seed46 and seed47, with action horizon 25, seed49 succeeded in 7/20. Seed46 also scored 7/20, while seed47 scored 5/20. Seed49 mean reward/coverage were 78.192/0.8036; seed47 reached 103.800/0.8598. This is mixed small-sample evidence, not a reliable improvement. Ten saved H.264 rollouts decoded successfully (the evaluator saves only ten of twenty by default). Full settings and per-episode values are in `results/act-seed49-4060-fixed20-20261213/`; the script and config are in `src/train_act_5k_seed49_4060_guarded.sh` and `configs/train-5000-fresh-coloraug-seed49-4060-run06.json`.


### Seed49 action horizon ablation (2026-12-13)

With the same seed49 checkpoint and the same 20 runtime-asserted fixed initial states, horizon 25 achieved 7/20 successes (mean reward 78.192; maximum coverage 0.8036); horizon 100 achieved 0/20 (reward 44.848; coverage 0.4578). The first frames of the ten saved clip pairs had mean pixel MAE 0.757/255. This supports shorter action chunks for this particular checkpoint/test set, not a universal conclusion. Ten clips per condition were saved and decoded. See `results/act-seed49-action-horizon-fixed20-20261213/`.

### Chunk-size 25 experiment (local RTX 4060, 2026-12-13)

A fresh 5,000-step ACT run (seed 50, batch 2, LR 5e-6, ColorJitter) used the same 20 held-out PushT states as the seed49 horizon experiment. The pretrained 100-chunk checkpoint was copied and its decoder and VAE positional embeddings were linearly interpolated to the chunk25 architecture; the source checkpoint remains intact. Training finished in 184 s with last logged loss 0.116. Evaluation at horizon 25 succeeded on 3/20 states (15%), with mean cumulative reward 96.398 and mean maximum coverage 0.7610. On the same states the seed49 chunk100 model at horizon25 scored 7/20. This single seed does not establish that chunk25 training is better. All ten saved H.264 clips decode; one ends early at 192 frames when the episode terminates. Summary and per-episode CSV: `results/act-chunk25-seed50-fixed20-20261213/`.

### Independent seed51 repeat

A second independent chunk100 fine-tune (seed51, same 100k initialization, 5,000 updates, batch 2, color augmentation, LR 5e-6) completed on the local RTX 4060. The final logged loss was 0.066. On the same 20 held-out states evaluated at a 25-step action horizon, seed51 succeeded 6/20 (30%), mean reward 93.820, and mean maximum coverage 0.8092. The seed49 chunk100 result was 7/20; the seed50 chunk25 experiment was 3/20. Ten saved H.264 videos decoded (three ended early after task termination). These small fixed-state trials show seed variation, so they do not establish reliable generalization. See `results/act-seed51-fixed20-h25-20261213/`.


### Independent seed51 unseen-random action-horizon evaluation (2026-12-14)

The seed51 checkpoint was evaluated on the same five previously unused randomized simulator seeds at both action horizons, with five episodes per seed and CPU inference. At 25 action steps it succeeded in 4/25 episodes (16%), mean cumulative reward 99.418, and mean peak normalized coverage reward 0.8320. At 100 action steps it succeeded in 0/25, mean reward 65.777, and mean peak coverage reward 0.5931. The paired mean differences (25 minus 100) were +33.641 reward and +0.2390 normalized coverage. This is one checkpoint and one small test block; it does not establish reliable completion or universal superiority of the shorter horizon. All 50 MP4s were decoded; four actual successful 25-step rollouts are preserved under `media/videos/`. Raw JSON, episode CSV, paired deltas, validation, and chart are in `results/act-seed51-unseen-horizon25-vs100-20261214/`.

### PushT demonstration data-quality audit (2026-12-14)

The pinned `lerobot/pusht` v3.0 episode metadata contains 206 demonstrations and 25,650 frames. In `gym-pusht==0.1.8`, success requires coverage greater than 0.95 and the normalized reward is `clip(coverage/0.95, 0, 1)`. The episode table reports no success flag and no episode with maximum normalized reward reaching 1.0; its maximum is 0.94888 (about 0.9014 raw coverage). These are near-target demonstrations, not success-labeled expert episodes. The audit and per-episode values are in `results/pusht-dataset-quality-audit-20261214/`; the original pinned cache was not changed.


### ACT high-return demonstration subset follow-up (seed52, 2026-12-14)

A fresh 5,000-step ACT fine-tune (seed52, batch2, AdamW 5e-6, ColorJitter) started from the unchanged 100k checkpoint and trained only on 103/206 demonstrations whose per-episode maximum normalized reward was at least the pinned dataset median (0.89673). Final logged loss was 0.066; training took 195 seconds on the local RTX 4060. None of these selected episodes carries a stored success flag.

On the same 20 runtime-asserted fixed simulator states used by seed49 and seed51, horizon 25 scored 2/20 terminal successes, mean cumulative reward 101.901 and mean maximum normalized coverage 0.8092. The unchanged 100k base scored 5/20 (113.836, 0.8469); full-data seed49 scored 7/20 (78.192, 0.8036); full-data seed51 scored 6/20 (93.820, 0.8092). The top-half data filter did not improve task success over full-data fine-tuning. Ten emitted rollout videos decoded; all 20 episode metrics and 40 reset assertions are retained. The result remains In Progress. See `results/act-seed52-top-half-fixed20-20261214/` and the 21-file web package.


## Seed57 ACT continuation and unseen-seed evaluation (2026-12-14)

A 20,000-step continuation started from the seed53 5,000-step checkpoint (nominal total 125,000 optimizer updates). Training ran on the local RTX 4060 Laptop GPU with batch size 2, fixed learning rate 2e-6, constant scheduler, and ColorJitter; the final logged loss was 0.055. CPU evaluation used the same five unseen PushT environment seeds (20261219–20261223), five episodes per seed, and the explicit 25-step action horizon used for seeds49/51/53. Seed57 reached 8/25 environment-reported successes (32%), equal to seed53 on this block. Mean cumulative reward was 62.538 and mean maximum normalized coverage was 0.7768, below seed53’s 63.547 and 0.8304. The continuation did not improve the matched sample. This small block is exploratory and does not establish robust completion. All 25 rollout videos decoded; per-seed raw evaluation files and aggregation are in `results/seed49-51-53-57-unseen-seeds19-23-20261214.json` and `runs/eval-act-seed57-unseen-random-*-5ep-h25-cpu-20261214/`.


## ACT seed53 vs seed57 — three unseen seed blocks

An additional CPU evaluation expanded each checkpoint to 75 episodes over three independent five-seed blocks. Seed53 reached 20/75 (26.7%), mean return 96.452, mean maximum normalized coverage 0.8484. Seed57 reached 18/75 (24.0%), mean return 77.034, coverage 0.7046. Per-block success counts show high variation; no paired-state or causal claim is made. All 150 episode videos decoded, with two successful seed57 rollouts included as sample demos. The seed57 continuation did not show a consistent overall improvement, and the project remains In Progress. See `results/act-seed53-vs-seed57-three-unseen-blocks-20261214/`.

## Seed58 training and repeated fixed-state review (2026-12-14)

A separate full-data fine-tune resumed from the saved 100,000-step ACT checkpoint and ran 5,000 optimizer steps on the local RTX 4060 Laptop GPU (batch size 2, ColorJitter, final logged loss 0.069). The resulting seed58 checkpoint was evaluated against seed53 on two 20-state PushT blocks at a 25-action horizon. The evaluation wrapper injected and runtime-asserted every reset state for both policies; the ten saved video pairs in each block had mean first-frame MAE below 0.78/255 and all videos decoded as H.264.

On the original fixed block, seed53 achieved 6/20 successes and seed58 7/20. On a second independently generated fixed block, both achieved 4/20. Across the two blocks, seed53 reached 10/40 (25.0%) and seed58 11/40 (27.5%). Mean return was 85.637 vs 83.573 and mean maximum normalized coverage was 0.7893 vs 0.7526, respectively. The one-success difference is small and coverage/reward do not improve consistently. This is a completed training and simulation demonstration, not evidence of a reliable policy or broad generalization. The project is marked Completed as a reproducible training and simulation demonstration; see `results/act-seed53-seed58-two-fixedblocks-20261214/summary.json`.

A separate randomized seed-argument block produced 8/25 seed58 successes, but initial states were not asserted as identical. It is reported separately and is not pooled with the fixed-state measurements. A first attempt to use randomly rotated PushT states with the legacy reset wrapper was rejected by its runtime assertion; that failed run and log remain preserved. The successful follow-up used fixed zero-angle positions and runtime assertions.
