# Transformer from Scratch — Character-Level Language Model

## Overview

A small decoder-only Transformer is implemented directly in PyTorch and trained from random initialization on the Tiny Shakespeare character corpus. It runs on the GMU workstation CPU and saves train/validation loss, generated text, model weights, and attention matrices.

## Technical Objectives

- Implement token and position embeddings, causal multi-head self-attention, residual blocks, and next-token prediction.
- Train and evaluate with a fixed train/validation split.
- Export interpretable attention and sampled generation artifacts.

## Technology Stack

Python 3.12, PyTorch CPU, NumPy, Matplotlib. The project does not use GPU, pretrained weights, or a hosted model.

## System Architecture

UTF-8 text is split by character, mapped to integer token IDs, and divided chronologically into 90% training and 10% validation. The decoder-only model predicts the next character under a lower-triangular causal mask. AdamW optimizes cross-entropy; sampled text and final-layer head attention are exported after training.

## Algorithm Explanation

For each token position, scaled dot-product self-attention computes query-key similarity, masks future positions, normalizes across visible context, and mixes values. Multiple heads learn separate context patterns. Position embeddings preserve order; residual MLP blocks refine the representation. The objective is next-character cross-entropy.

## Implementation Details

Core code is in `src/train.py`. Configuration is in `configs/train.json`: 128-character context, 96-dimensional embeddings, 4 heads, 2 blocks, batch 32, AdamW learning rate 3e-4, 800 optimizer steps, and seed 1337. Training is CPU-only with eight CPU threads.

## Experimental Setup

The source corpus is Tiny Shakespeare (`karpathy/char-rnn`), approximately 1.1 MB. The model begins with random parameters. The first 90% of the corpus is training text; the last 10% is held out for validation loss. All run files are under `runs/transformer-cpu-01/`.

## Results

The 800-step CPU run took 57.8 seconds and produced 242,400 parameters. Final training cross-entropy was 2.564 and held-out validation cross-entropy was 2.558. The run, generated sample, model checkpoint, and attention matrix are preserved under `runs/transformer-cpu-02/`. Loss measures next-character prediction on this small corpus; it does not measure factuality or broad language competence. The first run's attention-export bug and retained partial output are preserved under `runs/transformer-cpu-01/` and the logs.

## Limitations

This intentionally tiny model and corpus are educational. Character-level generation is inefficient and the model can overfit or emit incoherent text. The contiguous split has some source-style overlap. It is not a general-purpose LLM and has no instruction-following capability.

## Installation

Create a Python 3.12 venv and install `requirements.txt` with the official PyTorch CPU wheel index. No CUDA or model download is required.

## Reproduction Instructions

Download `data/input.txt` from the attributed source, verify its SHA-256 in `sources.md`, install the pinned requirements, and run `python src/train.py`. The script refuses to overwrite an existing run directory; change `OUT` to create a separate experiment.

## References

- Tiny Shakespeare source and character-RNN project: https://github.com/karpathy/char-rnn
- nanoGPT Shakespeare character preparation notes: https://github.com/karpathy/nanoGPT/blob/master/data/shakespeare_char/prepare.py
- Attention Is All You Need: https://arxiv.org/abs/1706.03762
- PyTorch: https://pytorch.org/

## Attribution

The training data is the Tiny Shakespeare sample corpus distributed by Andrej Karpathy's `char-rnn` repository. The Transformer implementation in `src/train.py` is a compact custom educational implementation, not a copy of the nanoGPT model code. PyTorch is BSD-style licensed. See `sources.md` for exact URLs and file hash.
