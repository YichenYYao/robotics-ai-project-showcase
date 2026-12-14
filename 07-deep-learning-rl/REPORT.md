# Deep Learning & Reinforcement Learning — Project Report

**Evidence in this category:** 3 project(s), 17 embedded screenshot(s), 3 MP4 demo video(s), plus source code, result data, and reproduction notes. A completed evidence package means the stated experiment and its records are present; it does not imply broad generalization or robust real-world performance.

## Skills demonstrated

PyTorch CNN training and evaluation, a small Transformer implemented and trained from scratch, and PPO training with paired-seed comparison against a random policy.

## CIFAR-10 CNN Image Classification

**Execution mode:** Custom Implementation / Training from Scratch / CPU.  
**Software / models:** Python 3.12.16, PyTorch 2.15.0+cpu, NumPy 2.5.5, Matplotlib 3.11.2, Pillow 13.0.0, CIFAR-10.

### What was run

Three convolution / batch-normalization / ReLU blocks with pooling feed a 256-unit dense feature layer and ten-class logits. Cross entropy and AdamW train all 620,810 parameters from random initialization. No pretrained model or GPU was used.

### Results

A custom 620,810-parameter CNN trained from random initialization on CIFAR-10 for four CPU epochs. Final held-out accuracy was 73.40% on 10,000 examples; checkpoint-based independent evaluation reproduced the saved confusion matrix.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `final_test_accuracy` | 0.734 |
| `test_loss` | 0.7647 |
| `confusion_matrix_accuracy` | 0.734 |
| `parameters` | 620810 |
| `epoch_compute_time_s` | 162.813 |

**Limitations:** Four epochs, one seed, no augmentation or hyperparameter sweep. Test accuracy is not comparable to tuned long-training baselines. Total wall time was not recorded. The first metrics export failed after training; final values were independently reconstructed from saved checkpoints/logs. The MP4 is a static results replay.

### Result charts

![CIFAR-10 CNN Image Classification: training loss](cnn-classifier/media/charts/training-loss.png)

<sub>training loss</sub>

![CIFAR-10 CNN Image Classification: accuracy](cnn-classifier/media/charts/accuracy.png)

<sub>accuracy</sub>

### Screenshots

![Training and test cross-entropy losses at each saved epoch.](cnn-classifier/media/screenshots/02-training-loss.png)

<sub>Training and test cross-entropy losses at each saved epoch.</sub>

![Training and held-out test accuracy at each saved epoch.](cnn-classifier/media/screenshots/03-accuracy.png)

<sub>Training and held-out test accuracy at each saved epoch.</sub>

### Demo video

[![Open CIFAR-10 CNN Image Classification demo video](cnn-classifier/media/screenshots/02-training-loss.png)](cnn-classifier/media/demo.mp4)

[Open or download the MP4 demo](cnn-classifier/media/demo.mp4)

**Project files:** [README](cnn-classifier/README.md) · [Technical notes](cnn-classifier/technical-notes.md) · [Source code](cnn-classifier/src) · [Project metadata](cnn-classifier/project.json) · [Raw metrics](cnn-classifier/metrics.json).

## Transformer from Scratch

**Execution mode:** Custom Implementation; Training from Scratch.  
**Software / models:** Python 3.12, PyTorch 2.10.0+cpu, NumPy 2.5.5, Matplotlib 3.11.2.

### What was run

architecture: 2-layer decoder-only Transformer; 96 embedding dimension; 4 causal attention heads; tied token and output embeddings; tokenization: character-level vocabulary; training: AdamW next-character cross-entropy; 800 optimizer steps; seed 1337; pretrainedWeights: False

### Results

A compact custom PyTorch Transformer trained from random initialization on Tiny Shakespeare, with real loss curves, generated text, and attention exports.

**Limitations:** Small educational model and corpus; Character-level outputs can be incoherent; Contiguous split can share style/content patterns; No instruction tuning or broad factual capability; Training loss does not establish general language competence

### Result charts

![Transformer from Scratch: training loss](transformer-from-scratch/media/charts/training-loss.webp)

<sub>training loss</sub>

![Transformer from Scratch: attention heatmap](transformer-from-scratch/media/charts/attention-heatmap.webp)

<sub>attention heatmap</sub>

### Screenshots

![Training and held-out validation cross-entropy measured during the CPU run.](transformer-from-scratch/media/thumbnails/01-training-loss-thumb.webp)

<sub>Training and held-out validation cross-entropy measured during the CPU run.</sub>

![Dataset size, run configuration, final losses, and measured training wall time.](transformer-from-scratch/media/thumbnails/05-run-summary-thumb.webp)

<sub>Dataset size, run configuration, final losses, and measured training wall time.</sub>

### Demo video

[![Open Transformer from Scratch demo video](transformer-from-scratch/media/thumbnails/01-training-loss-thumb.webp)](transformer-from-scratch/media/demo.mp4)

[Open or download the MP4 demo](transformer-from-scratch/media/demo.mp4)

**Project files:** [README](transformer-from-scratch/README.md) · [Technical notes](transformer-from-scratch/technical-notes.md) · [Source code](transformer-from-scratch/src) · [Project metadata](transformer-from-scratch/project.json) · [Raw metrics](transformer-from-scratch/metrics.json).

## PPO CartPole Policy Evaluation

**Execution mode:** Training from Scratch / Simulation.  
**Software / models:** gymnasium==1.4.0, stable-baselines3==2.9.2, torch==2.11.0, numpy==2.4.6, Pillow==12.3.0, matplotlib==3.11.2.

### What was run

Stable-Baselines3 PPO trained on CPU for 30,720 steps with seed 23. Each evaluation policy resets the same 20 seeds (700–719); random actions are seeded independently per episode. The MP4 is a drawn replay of saved Gymnasium rollout states with sampling and comparison cards.

### Results

On 20 paired CartPole-v1 evaluation seeds, mean returns were 446.95 for deterministic PPO and 21.10 for random actions. PPO reached the 500-step limit in 8/20 runs; the random baseline reached it in 0/20.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `Random.mean_return` | 21.1 |
| `PPO.mean_return` | 446.95 |
| `Random.std_return` | 8.5668 |
| `Random.episodes_at_500` | 0 |
| `PPO.std_return` | 49.4949 |
| `PPO.episodes_at_500` | 8 |

**Limitations:** Single training seed, short simulator task, finite evaluation seed set. The random policy is a baseline rather than an alternative trained controller.

### Result charts

![PPO CartPole Policy Evaluation: training return](ppo-cartpole/media/charts/training-return.png)

<sub>training return</sub>

### Screenshots

![A summary compares outcomes across the 20 evaluation seeds.](ppo-cartpole/media/screenshots/05-final-evaluation.png)

<sub>A summary compares outcomes across the 20 evaluation seeds.</sub>

![Both policies start from the same simulated state.](ppo-cartpole/media/screenshots/01-initial-state.png)

<sub>Both policies start from the same simulated state.</sub>

### Demo video

[![Open PPO CartPole Policy Evaluation demo video](ppo-cartpole/media/screenshots/05-final-evaluation.png)](ppo-cartpole/media/demo.mp4)

[Open or download the MP4 demo](ppo-cartpole/media/demo.mp4)

**Project files:** [README](ppo-cartpole/README.md) · [Technical notes](ppo-cartpole/technical-notes.md) · [Source code](ppo-cartpole/src) · [Project metadata](ppo-cartpole/project.json) · [Raw metrics](ppo-cartpole/metrics.json).

---

Results are tied to the stated implementation mode and test scope. Simulation, public-dataset replay, pretrained inference, fine-tuning, and training from scratch are distinct claims; use the project documentation and source records to interpret each one.
