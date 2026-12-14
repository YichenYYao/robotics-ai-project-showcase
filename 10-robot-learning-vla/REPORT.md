# Robot Learning & VLA — Project Report

**Evidence in this category:** 3 project(s), 41 embedded screenshot(s), 3 MP4 demo video(s), plus source code, result data, and reproduction notes. A completed evidence package means the stated experiment and its records are present; it does not imply broad generalization or robust real-world performance.

## Skills demonstrated

LeRobot public dataset inspection, ACT behavior cloning and matched-state PushT evaluation, and released Diffusion Policy inference in simulation. Public data replay and pretrained inference are identified separately from training.

## LeRobot PushT Dataset Replay and Analysis

**Execution mode:** Public Dataset Replay; Custom Implementation.  
**Software / models:** LeRobot 0.4.4 dataset API, Python 3.12, NumPy, Matplotlib, Pillow.

### What was run

Public episode 0 is exported through LeRobotDataset; a CPU analysis script parses the included CSV and creates plots and image cards. No model inference or training is performed.

### Results

Analyzed one public PushT expert episode: 161 frames at 10 Hz; the recorded terminal success flag is false.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `meanReward` | 0.3169 |
| `terminalSuccess` | No |
| `frameCount` | 161 |
| `durationSeconds` | 16 |
| `episodeCount` | 1 |
| `samplingRateHz` | 10 |
| `agentPathLengthNativeUnits` | 1248 |

**Limitations:** Single public demonstration episode; PushT state/action sample has no robot joint states; No hardware teleoperation or robot deployment was performed; Video is a 15-second H.264 montage of evidence cards, not a continuous simulation recording.

### Result charts

![LeRobot PushT Dataset Replay and Analysis: state action trajectory](lerobot-dataset/media/charts/state-action-trajectory.png)

<sub>state action trajectory</sub>

![LeRobot PushT Dataset Replay and Analysis: state action timeseries](lerobot-dataset/media/charts/state-action-timeseries.png)

<sub>state action timeseries</sub>

### Screenshots

![Observed agent point and demonstrated control-point path in native PushT units.](lerobot-dataset/media/screenshots/02-state-action-trajectory.png)

<sub>Observed agent point and demonstrated control-point path in native PushT units.</sub>

![Per-frame dataset reward and the actual unsuccessful terminal flag.](lerobot-dataset/media/screenshots/04-reward-and-outcome.png)

<sub>Per-frame dataset reward and the actual unsuccessful terminal flag.</sub>

### Demo video

[![Open LeRobot PushT Dataset Replay and Analysis demo video](lerobot-dataset/media/screenshots/02-state-action-trajectory.png)](lerobot-dataset/media/demo.mp4)

[Open or download the MP4 demo](lerobot-dataset/media/demo.mp4)

**Project files:** [README](lerobot-dataset/README.md) · [Technical notes](lerobot-dataset/technical-notes.md) · [Source code](lerobot-dataset/src) · [Project metadata](lerobot-dataset/project.json) · [Raw metrics](lerobot-dataset/metrics.json).

## ACT Imitation Learning on PushT

**Execution mode:** Open-source Reproduction; Fine-tuning; Simulation; Public Dataset Replay.  
**Software / models:** Python 3.12.3, PyTorch 2.10.0+cu128, LeRobot 0.4.4, Gymnasium, gym-pusht 0.1.8, Pymunk, OpenCV, Matplotlib, Python 3.11.18 (local follow-up environment), NVIDIA GeForce RTX 4060 Laptop GPU.

### What was run

LeRobot ACT policy with a torchvision ImageNet-pretrained ResNet-18 visual backbone and behavior-cloning training on the version-pinned public PushT demonstrations. The 100k checkpoint resumes from the 90k checkpoint; the final 10k optimizer steps ran on CPU to avoid GPU contention.

### Results

A full-data seed58 fine-tune completed 5,000 steps on RTX 4060. Across two 20-state asserted blocks, it achieved 11/40 PushT successes versus 10/40 for seed53; results are mixed and the policy remains unreliable.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `latestIndependentRun.meanMaximumCoverageReward` | 0.5803 |
| `meanSumReward` | 41.4408 |
| `meanMaximumReward` | 0.4222 |
| `latestIndependentRun.finalLoggedLoss` | 0.072 |
| `latestIndependentRun.meanCumulativeReward` | 54.1639 |
| `independentTrainingSeed43vs44.trainingSeed43.meanMaximumCoverageReward` | 0.4446 |
| `independentTrainingSeed43vs44.trainingSeed44.meanMaximumCoverageReward` | 0.5803 |
| `generalizationAcross10Seeds.trainingSeed43.meanMaximumCoverageReward` | 0.384 |

**Limitations:** Evaluation uses five fixed seeds with eight episodes each; broader task variation remains untested.; The visual backbone uses ImageNet-pretrained ResNet-18 weights.; This is simulation with a public dataset, not a physical robot demonstration.; The loss chart covers the final continuation log excerpt, not the entire training history.; The demo is a saved Gymnasium rollout re-encoded at 30 fps by repeating 10 Hz source frames; no time compression or synthetic actions were added.; Across the 100k and fresh 105k checkpoints, performance varies by metric: the fresh run reached 4/40 successes and higher mean maximum coverage, but lower mean cumulative reward than 100k. Only one training seed and five fixed evaluation seeds were tested.; A second 5k fine-tune seed improved mean cumulative reward and maximum coverage on the same fixed 40 episodes but scored 0/40 success, versus 4/40 for seed 43; the result is mixed and the project remains In Progress.; Both 5k policies were evaluated on 40 additional episodes across five new simulator seeds; neither succeeded on any new-seed episode. Higher partial reward for seed 44 does not establish reliable task completion.; Inference-time temporal ensembling (coefficient 0.01, one action step) produced 0/40 successes for each fine-tuned checkpoint on five new seeds; paired partial-reward metrics were lower than the no-ensemble baseline.; The third fine-tuning ablation disabled all image transforms and yielded 3/80 successes on one training seed; successes appeared only on simulator seeds 1000–1002. This does not establish a reliable policy or a causal benefit from disabling augmentation.; The corrected 2e-6 follow-up produced 0/40 PushT successes over five seed groups; partial coverage reward does not establish task completion.; 12 held-out seed groups and 60 episodes per setting; more independent seeds are needed for a reliability claim.; ACT success remains limited: the seed51 checkpoint succeeded in 4/25 unseen randomized episodes at horizon 25 and 0/25 at horizon 100.; The pinned PushT demonstration metadata has no success-labeled episodes; all 206 stored episodes have false next.success and peak normalized reward below 1.0.; The selected dataset subset has no stored success labels; all 206 pinned episodes fail the official success threshold according to their episode metadata.; Top-half seed52 scored fewer terminal successes than full-data seed49/seed51 on the same 20 fixed initial states; mean peak coverage was similar to seed51.; One training seed and one 20-state block do not establish generalization.; The evaluator emitted 10 videos for 20 episodes; all episode metrics were saved.; Across two asserted 20-state blocks, seed58 achieved 11/40 and seed53 10/40 successes; seed58 had lower aggregate reward and coverage. This demonstrates the trained policy can perform the task in simulation but is not reliable and no broad generalization is established.

### Result charts

![ACT Imitation Learning on PushT: training loss](act-imitation/media/charts/training-loss.png)

<sub>training loss</sub>

![ACT Imitation Learning on PushT: heldout evaluation](act-imitation/media/charts/heldout-evaluation.png)

<sub>heldout evaluation</sub>

### Screenshots

![Measured 100k-step training and pooled 40-episode evaluation summary across five fixed seeds.](act-imitation/media/screenshots/01-run-overview.png)

<sub>Measured 100k-step training and pooled 40-episode evaluation summary across five fixed seeds.</sub>

![ACT loss values extracted from the final continuation training log; this is not the full 100k-step history.](act-imitation/media/screenshots/04-training-loss.png)

<sub>ACT loss values extracted from the final continuation training log; this is not the full 100k-step history.</sub>

### Demo video

[![Open ACT Imitation Learning on PushT demo video](act-imitation/media/screenshots/01-run-overview.png)](act-imitation/media/demo-action-horizon-25-successes.mp4)

[Open or download the MP4 demo](act-imitation/media/demo-action-horizon-25-successes.mp4)

**Project files:** [README](act-imitation/README.md) · [Technical notes](act-imitation/technical-notes.md) · [Source code](act-imitation/src) · [Project metadata](act-imitation/project.json) · [Raw metrics](act-imitation/metrics.json).

## LeRobot PushT Diffusion Policy

**Execution mode:** Pretrained Model Inference / Simulation.  
**Software / models:** LeRobot 0.4.4, gym-pusht 0.1.8, PyTorch 2.10.0 (CUDA 12.8), Transformers 4.57.6.

### What was run

The released pixel-based Diffusion Policy was evaluated in gym-pusht using LeRobot. Image observations and agent state condition the model, which predicts a sequence of actions. The 1080p demo combines two successful simulator recordings in order at the original 10 fps.

### Results

The released checkpoint succeeded on 5 of 8 rollout seeds. Mean cumulative reward was 104.52 and mean maximum reward was 0.9920.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `avg_sum_reward` | 104.5219 |
| `avg_max_reward` | 0.992 |
| `pc_success` | 62.5 |
| `n_episodes` | 8 |
| `successes` | 5 |
| `eval_s` | 82.5897 |
| `eval_ep_s` | 10.3237 |

**Limitations:** Eight simulator episodes with one released checkpoint. The edited demo shows two successes while the original videos and metrics retain all outcomes. We evaluated the public checkpoint.

### Result charts

![LeRobot PushT Diffusion Policy: public demo trajectory](pusht-diffusion/media/charts/public-demo-trajectory.png)

<sub>public demo trajectory</sub>

### Screenshots

![Public dataset episode 0 shows the recorded agent state and action targets.](pusht-diffusion/media/screenshots/public-demo-trajectory.png)

<sub>Public dataset episode 0 shows the recorded agent state and action targets.</sub>

![Successful rollout 2 at its early stage.](pusht-diffusion/media/screenshots/episode-2-frame-006.png)

<sub>Successful rollout 2 at its early stage.</sub>

### Demo video

[![Open LeRobot PushT Diffusion Policy demo video](pusht-diffusion/media/screenshots/public-demo-trajectory.png)](pusht-diffusion/media/demo.mp4)

[Open or download the MP4 demo](pusht-diffusion/media/demo.mp4)

**Project files:** [README](pusht-diffusion/README.md) · [Technical notes](pusht-diffusion/technical-notes.md) · [Source code](pusht-diffusion/src) · [Project metadata](pusht-diffusion/project.json) · [Raw metrics](pusht-diffusion/metrics.json).

---

Results are tied to the stated implementation mode and test scope. Simulation, public-dataset replay, pretrained inference, fine-tuning, and training from scratch are distinct claims; use the project documentation and source records to interpret each one.
