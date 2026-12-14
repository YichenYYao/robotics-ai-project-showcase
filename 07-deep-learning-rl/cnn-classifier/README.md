# CIFAR-10 CNN Classifier

## Overview

A compact convolutional neural network is initialized randomly and trained on the official CIFAR-10 train split. A held-out test split is evaluated after each epoch. This is a CPU-only, small-scale training run on the GMU workstation.

## Technical Objectives

- Implement a CNN classifier in PyTorch without pretrained weights.
- Train on 50,000 CIFAR-10 examples and evaluate on the separate 10,000-example test set.
- Record per-epoch training/test loss and accuracy, plus a final confusion matrix.
- Export charts from the actual saved metrics.

## Technology Stack

Python 3.12.16, PyTorch 2.15.0+cpu, NumPy 2.5.5, Matplotlib 3.11.2, Pillow 13.0.0.

## System Architecture

32×32 RGB input → three convolution / batch-normalization / ReLU blocks with 2× pooling → 256-unit dense feature layer → 10-class linear logits. The classifier uses cross-entropy loss and AdamW. Per-channel mean and standard deviation are computed from the training partition only and applied to both train and test inputs.

## Algorithm Explanation

Convolutions learn local color/edge/texture features. Pooling reduces spatial resolution and computation while increasing receptive field. Batch normalization stabilizes intermediate activations. The final logits are optimized with cross entropy; test predictions are counted in a 10×10 confusion matrix. All weights start from the PyTorch random initialization.

## Implementation Details

- `src/train.py`: CIFAR archive download with MD5 verification, safe extraction, CNN, training loop, evaluation and checkpoint saves.
- `configs/train.json`: seed, four epochs, batch size, learning rate, regularization and class order.
- `runs/cnn-03/metrics/metrics.json`: per-epoch metrics, runtime, model parameter count and normalization values.
- `runs/cnn-03/metrics/confusion-matrix.csv`: held-out test confusion matrix.

Two slow download attempts were stopped after preserving partial files and logs. A bounded four-part HTTP range downloader then retrieved the CIFAR-10 Python archive from the BrainChip mirror and verified the official MD5 `c58f30108f718f92721af3b95e74349a` before extraction. The complete archive stays on the workstation; partial download files and failed attempt logs are preserved locally. Raw CIFAR images are not included in the web export.

## Experimental Setup

CPU-only PyTorch with `CUDA_VISIBLE_DEVICES` empty, four CPU threads, seed 42, batch size 256, four epochs, AdamW learning rate 0.001 and weight decay 0.0001. The full 50,000/10,000 split is used. No GPU was used.

## Results

The four-epoch CPU training run reached 78.446% training accuracy and 73.40% held-out test accuracy (test loss 0.7647) on 10,000 test images. Test accuracy by epoch was 63.70%, 70.41%, 72.00%, and 73.40%. Recorded epoch compute time totaled 162.81 s; end-to-end wall time was not captured. After all four epochs and checkpoints had been saved, the original process failed while writing its final JSON because the archive digest variable was out of scope. Metrics were reconstructed from preserved logs and checkpoint, then all 10,000 held-out predictions and the confusion matrix were recomputed independently; the recomputed accuracy matched the saved confusion matrix exactly. Training was not repeated. No result is extrapolated beyond the four-epoch run.

## Limitations

- Four epochs are a short demonstration; accuracy is not comparable to tuned or long-trained CIFAR-10 baselines.
- No data augmentation, hyperparameter search, GPU run or multiple-seed evaluation was performed.
- CIFAR-10’s source page requests citation but does not state a clear dataset license in the download section. The raw dataset stays on the workstation and this web export contains aggregate metrics only, not source images.
- The demonstration video is a static replay of true run panels.

## Installation and Reproduction

See [reproduction.md](reproduction.md). The project downloads the public dataset from a mirror, verifies its MD5 against the official CIFAR-10 page, then trains and evaluates from scratch.

## References and Attribution

- CIFAR-10 dataset page and MD5: <https://cave.cs.toronto.edu/kriz/cifar.html>.
- CIFAR-10 mirror used after measuring a slow official download endpoint: <https://data.brainchip.com/dataset-mirror/cifar10/>.
- Dataset paper: Alex Krizhevsky, 2009, *Learning Multiple Layers of Features from Tiny Images*.
- PyTorch: <https://pytorch.org/>; Matplotlib: <https://matplotlib.org/>; NumPy: <https://numpy.org/>.
