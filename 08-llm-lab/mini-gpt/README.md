# Mini GPT Character-Level Pretraining

## Overview

This project trains a compact decoder-only Transformer from random initialization on the Tiny Shakespeare text corpus. It uses a character tokenizer and a small CPU model to make next-token prediction, causal attention, training loss, and text generation inspectable without a pretrained checkpoint.

## Technical Objectives

- Implement token and position embeddings, masked multi-head self-attention, residual blocks, LayerNorm, and an autoregressive output head.
- Train on an explicit train/validation/test split and preserve raw loss measurements.
- Compare unedited generations from initialization through update 800 and inspect a real attention tensor.

## Technology Stack

Python 3.12.3, PyTorch 2.15.0+cpu, NumPy 2.5.5, Matplotlib 3.6.3, Pillow 10.2.0, GStreamer 1.24.2.

## System Architecture

Characters are mapped to integer IDs, combined with learned position embeddings, and passed through three pre-LayerNorm decoder blocks. Each block applies a lower-triangular causal mask to four attention heads, followed by a 4× feed-forward network. The final linear head shares weights with the token embedding and predicts one of 65 character symbols.

## Algorithm Explanation

For a context of 96 characters, the model predicts the next character at every position using cross-entropy. AdamW updates the 350,304-parameter model. The training corpus is split contiguously into 80% training, 10% validation, and 10% test segments before batching; batches are sampled uniformly from valid offsets within each segment. Generation samples autoregressively with temperature 0.8 and top-k 20.

## Implementation Details

The complete model and training loop are in [`src/train_gpt.py`](src/train_gpt.py). Causal masking is applied before softmax in `CausalSelfAttention`. The small three-block configuration is in [`configs/training.json`](configs/training.json). A recovery utility exports evaluation and attention artifacts from the already-saved checkpoint, while [`src/render_assets.py`](src/render_assets.py) draws media from recorded outputs.

## Experimental Setup

The 1,115,394-character Tiny Shakespeare file has 65 unique characters. Training used seed 2026, six CPU threads, batch size 32, context length 96, four heads, three decoder layers, dropout 0.1, AdamW learning rate 0.0005, weight decay 0.01, gradient clipping at 1.0, and 800 optimizer updates. PyTorch reported CUDA unavailable. The run took 63.66 seconds for the training loop.

## Results

The randomized held-out test-batch cross-entropy estimate decreased from 4.1914 to 2.2010 nats per character. A separate full-block pass over the contiguous test segment measured 2.2005 nats/character, or 3.1747 bits/character. Validation loss decreased from 4.1955 to 2.2054. These results show that the model learned corpus-level character patterns on this small run; generated text remains noisy and does not establish general language understanding.

## Limitations

The corpus is small, the split is contiguous rather than shuffled, evaluation uses one seed, and the model has only 350,304 parameters. Because the source concatenates plays in order, the held-out tail may differ in play composition from training. The demo video is a time-compressed reel of real plots and saved outputs, not a screen recording of training. No pretrained model or downloaded model weights were used.

## Installation

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p data
if [ ! -f data/tinyshakespeare.txt ]; then
  curl -L --fail https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt
fi
```

## Reproduction Instructions

See [`reproduction.md`](reproduction.md). The training command requires a fresh output directory; the published `results/run-02` files are retained as the measured experiment.

## References and Attribution

The Tiny Shakespeare text comes from Andrej Karpathy’s public `char-rnn` repository. The text is Shakespeare’s public-domain literary work; the repository does not attach a separate license file specifically to the corpus. The model implementation in this project is original and does not copy nanoGPT source. See [`sources.md`](sources.md) for URLs and the exact data checksum.
