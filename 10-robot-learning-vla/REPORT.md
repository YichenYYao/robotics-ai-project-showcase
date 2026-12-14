# Robot Learning & VLA — Category Report

**Evidence package:** 3 completed project(s), 38 indexed screenshot(s), and 3 representative demo video(s). Completion means the source, results, documentation, and evidence were collected for the stated scope; it does not mean every learned policy achieved robust performance.

## Demonstrated capabilities

LeRobot public dataset inspection, ACT behavior cloning and matched-state PushT evaluation, and released Diffusion Policy inference in simulation. Public data replay and pretrained inference are identified separately from training.

## Project records

### LeRobot PushT Dataset Replay and Analysis

- **Execution mode:** Public Dataset Replay; Custom Implementation.
- **Technologies:** LeRobot 0.4.4 dataset API, Python 3.12, NumPy, Matplotlib, Pillow.
- **Implementation:** Public episode 0 is exported through LeRobotDataset; a CPU analysis script parses the included CSV and creates plots and image cards. No model inference or training is performed.
- **Measured result:** Analyzed one public PushT expert episode: 161 frames at 10 Hz; the recorded terminal success flag is false.
- **Limitations:** Single public demonstration episode; PushT state/action sample has no robot joint states; No hardware teleoperation or robot deployment was performed; Video is a 15-second H.264 montage of evidence cards, not a continuous simulation recording.
- **Evidence:** [README](lerobot-dataset/README.md) · [Technical notes](lerobot-dataset/technical-notes.md) · [Source code](lerobot-dataset/src) · [Metadata](lerobot-dataset/project.json) · [Metrics](lerobot-dataset/metrics.json) · [Demo video](lerobot-dataset/media/demo.mp4) · [Screenshots](lerobot-dataset/media/screenshots/).

### ACT Imitation Learning on PushT

- **Execution mode:** Open-source Reproduction; Fine-tuning; Simulation; Public Dataset Replay.
- **Technologies:** Python 3.12.3, PyTorch 2.10.0+cu128, LeRobot 0.4.4, Gymnasium, gym-pusht 0.1.8, Pymunk, OpenCV, Matplotlib, Python 3.11.18 (local follow-up environment), NVIDIA GeForce RTX 4060 Laptop GPU.
- **Implementation:** LeRobot ACT policy with a torchvision ImageNet-pretrained ResNet-18 visual backbone and behavior-cloning training on the version-pinned public PushT demonstrations. The 100k checkpoint resumes from the 90k checkpoint; the final 10k optimizer steps ran on CPU to avoid GPU contention.
- **Measured result:** A full-data seed58 fine-tune completed 5,000 steps on RTX 4060. Across two 20-state asserted blocks, it achieved 11/40 PushT successes versus 10/40 for seed53; results are mixed and the policy remains unreliable.
- **Limitations:** Evaluation uses five fixed seeds with eight episodes each; broader task variation remains untested.; The visual backbone uses ImageNet-pretrained ResNet-18 weights.; This is simulation with a public dataset, not a physical robot demonstration.; The loss chart covers the final continuation log excerpt, not the entire training history.; The demo is a saved Gymnasium rollout re-encoded at 30 fps by repeating 10 Hz source frames; no time compression or synthetic actions were added.; Across the 100k and fresh 105k checkpoints, performance varies by metric: the fresh run reached 4/40 successes and higher mean maximum coverage, but lower mean cumulative reward than 100k. Only one training seed and five fixed evaluation seeds were tested.; A second 5k fine-tune seed improved mean cumulative reward and maximum coverage on the same fixed 40 episodes but scored 0/40 success, versus 4/40 for seed 43; the result is mixed and the project remains In Progress.; Both 5k policies were evaluated on 40 additional episodes across five new simulator seeds; neither succeeded on any new-seed episode. Higher partial reward for seed 44 does not establish reliable task completion.; Inference-time temporal ensembling (coefficient 0.01, one action step) produced 0/40 successes for each fine-tuned checkpoint on five new seeds; paired partial-reward metrics were lower than the no-ensemble baseline.; The third fine-tuning ablation disabled all image transforms and yielded 3/80 successes on one training seed; successes appeared only on simulator seeds 1000–1002. This does not establish a reliable policy or a causal benefit from disabling augmentation.; The corrected 2e-6 follow-up produced 0/40 PushT successes over five seed groups; partial coverage reward does not establish task completion.; 12 held-out seed groups and 60 episodes per setting; more independent seeds are needed for a reliability claim.; ACT success remains limited: the seed51 checkpoint succeeded in 4/25 unseen randomized episodes at horizon 25 and 0/25 at horizon 100.; The pinned PushT demonstration metadata has no success-labeled episodes; all 206 stored episodes have false next.success and peak normalized reward below 1.0.; The selected dataset subset has no stored success labels; all 206 pinned episodes fail the official success threshold according to their episode metadata.; Top-half seed52 scored fewer terminal successes than full-data seed49/seed51 on the same 20 fixed initial states; mean peak coverage was similar to seed51.; One training seed and one 20-state block do not establish generalization.; The evaluator emitted 10 videos for 20 episodes; all episode metrics were saved.; Across two asserted 20-state blocks, seed58 achieved 11/40 and seed53 10/40 successes; seed58 had lower aggregate reward and coverage. This demonstrates the trained policy can perform the task in simulation but is not reliable and no broad generalization is established.
- **Evidence:** [README](act-imitation/README.md) · [Technical notes](act-imitation/technical-notes.md) · [Source code](act-imitation/src) · [Metadata](act-imitation/project.json) · [Metrics](act-imitation/metrics.json) · [Demo video](act-imitation/media/demo-action-horizon-25-successes.mp4) · [Screenshots](act-imitation/media/screenshots/).

### LeRobot PushT Diffusion Policy

- **Execution mode:** Pretrained Model Inference / Simulation.
- **Technologies:** LeRobot 0.4.4, gym-pusht 0.1.8, PyTorch 2.10.0 (CUDA 12.8), Transformers 4.57.6.
- **Implementation:** The released pixel-based Diffusion Policy was evaluated in gym-pusht using LeRobot. Image observations and agent state condition the model, which predicts a sequence of actions. The 1080p demo combines two successful simulator recordings in order at the original 10 fps.
- **Measured result:** The released checkpoint succeeded on 5 of 8 rollout seeds. Mean cumulative reward was 104.52 and mean maximum reward was 0.9920.
- **Limitations:** Eight simulator episodes with one released checkpoint. The edited demo shows two successes while the original videos and metrics retain all outcomes. We evaluated the public checkpoint.
- **Evidence:** [README](pusht-diffusion/README.md) · [Technical notes](pusht-diffusion/technical-notes.md) · [Source code](pusht-diffusion/src) · [Metadata](pusht-diffusion/project.json) · [Metrics](pusht-diffusion/metrics.json) · [Demo video](pusht-diffusion/media/demo.mp4) · [Screenshots](pusht-diffusion/media/screenshots/).

## Reproduction and interpretation

Use the linked project README and `reproduction.md` for the exact commands and pinned dependencies. The project metadata records execution mode, environment, sources, and licensing notes. Pretrained inference, fine-tuning, open-source reproduction, and custom implementation are labeled separately; do not infer real-hardware validation from simulation results.
