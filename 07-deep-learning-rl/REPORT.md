# Deep Learning & Reinforcement Learning — Category Report

**Evidence package:** 3 completed project(s), 17 indexed screenshot(s), and 3 representative demo video(s). Completion means the source, results, documentation, and evidence were collected for the stated scope; it does not mean every learned policy achieved robust performance.

## Demonstrated capabilities

PyTorch CNN training and evaluation, a small Transformer implemented and trained from scratch, and PPO training with paired-seed comparison against a random policy.

## Project records

### CIFAR-10 CNN Image Classification

- **Execution mode:** Custom Implementation / Training from Scratch / CPU.
- **Technologies:** Python 3.12.16, PyTorch 2.15.0+cpu, NumPy 2.5.5, Matplotlib 3.11.2, Pillow 13.0.0, CIFAR-10.
- **Implementation:** Three convolution / batch-normalization / ReLU blocks with pooling feed a 256-unit dense feature layer and ten-class logits. Cross entropy and AdamW train all 620,810 parameters from random initialization. No pretrained model or GPU was used.
- **Measured result:** A custom 620,810-parameter CNN trained from random initialization on CIFAR-10 for four CPU epochs. Final held-out accuracy was 73.40% on 10,000 examples; checkpoint-based independent evaluation reproduced the saved confusion matrix.
- **Limitations:** Four epochs, one seed, no augmentation or hyperparameter sweep. Test accuracy is not comparable to tuned long-training baselines. Total wall time was not recorded. The first metrics export failed after training; final values were independently reconstructed from saved checkpoints/logs. The MP4 is a static results replay.
- **Evidence:** [README](cnn-classifier/README.md) · [Technical notes](cnn-classifier/technical-notes.md) · [Source code](cnn-classifier/src) · [Metadata](cnn-classifier/project.json) · [Metrics](cnn-classifier/metrics.json) · [Demo video](cnn-classifier/media/demo.mp4) · [Screenshots](cnn-classifier/media/screenshots/).

### Transformer from Scratch

- **Execution mode:** Custom Implementation; Training from Scratch.
- **Technologies:** Python 3.12, PyTorch 2.10.0+cpu, NumPy 2.5.5, Matplotlib 3.11.2.
- **Implementation:** {'architecture': '2-layer decoder-only Transformer; 96 embedding dimension; 4 causal attention heads; tied token and output embeddings', 'tokenization': 'character-level vocabulary', 'training': 'AdamW next-character cross-entropy; 800 optimizer steps; seed 1337', 'pretrainedWeights': False}
- **Measured result:** A compact custom PyTorch Transformer trained from random initialization on Tiny Shakespeare, with real loss curves, generated text, and attention exports.
- **Limitations:** Small educational model and corpus; Character-level outputs can be incoherent; Contiguous split can share style/content patterns; No instruction tuning or broad factual capability; Training loss does not establish general language competence
- **Evidence:** [README](transformer-from-scratch/README.md) · [Technical notes](transformer-from-scratch/technical-notes.md) · [Source code](transformer-from-scratch/src) · [Metadata](transformer-from-scratch/project.json) · [Metrics](transformer-from-scratch/metrics.json) · [Demo video](transformer-from-scratch/media/demo.mp4) · [Screenshots](transformer-from-scratch/media/screenshots/).

### PPO CartPole Policy Evaluation

- **Execution mode:** Training from Scratch / Simulation.
- **Technologies:** gymnasium==1.4.0, stable-baselines3==2.9.2, torch==2.11.0, numpy==2.4.6, Pillow==12.3.0, matplotlib==3.11.2.
- **Implementation:** Stable-Baselines3 PPO trained on CPU for 30,720 steps with seed 23. Each evaluation policy resets the same 20 seeds (700–719); random actions are seeded independently per episode. The MP4 is a drawn replay of saved Gymnasium rollout states with sampling and comparison cards.
- **Measured result:** On 20 paired CartPole-v1 evaluation seeds, mean returns were 446.95 for deterministic PPO and 21.10 for random actions. PPO reached the 500-step limit in 8/20 runs; the random baseline reached it in 0/20.
- **Limitations:** Single training seed, short simulator task, finite evaluation seed set. The random policy is a baseline rather than an alternative trained controller.
- **Evidence:** [README](ppo-cartpole/README.md) · [Technical notes](ppo-cartpole/technical-notes.md) · [Source code](ppo-cartpole/src) · [Metadata](ppo-cartpole/project.json) · [Metrics](ppo-cartpole/metrics.json) · [Demo video](ppo-cartpole/media/demo.mp4) · [Screenshots](ppo-cartpole/media/screenshots/).

## Reproduction and interpretation

Use the linked project README and `reproduction.md` for the exact commands and pinned dependencies. The project metadata records execution mode, environment, sources, and licensing notes. Pretrained inference, fine-tuning, open-source reproduction, and custom implementation are labeled separately; do not infer real-hardware validation from simulation results.
