# Verifiable Qwen GRPO Arithmetic Fine-tuning

## Overview

This project runs a small, real Group Relative Policy Optimization (GRPO) experiment using TRL and a LoRA adapter on a cached Qwen2.5-0.5B-Instruct model. A programmatic reward checks whether each completion contains the exact integer answer in an `<answer>` tag. Sixteen synthetic arithmetic prompts form the training set; eight independent prompts measure exact-match behavior before and after training.

## Technical objectives

- Execute GRPO updates on the RTX 3090 with a bounded generation batch.
- Use a deterministic reward function for formatting and exact arithmetic correctness.
- Save the LoRA adapter, raw trainer logs, configuration, generated samples, and held-out results.
- Avoid claiming broad reasoning gains from a small single-seed experiment.

## Technology stack and architecture

Python 3.12, PyTorch 2.7.1 + CUDA 12.8, Transformers 4.51.3, TRL 0.18.2, PEFT 0.15.2, Accelerate and Datasets. TRL samples two completions per prompt, computes verifier rewards, forms group-relative advantages, and updates only the LoRA adapter parameters.

## Experimental setup

The experiment uses 16 training expressions, 8 held-out expressions, seed 42, three epochs, four prompts per device batch, two generated completions per prompt, and at most 64 generated tokens. Generation uses Transformers directly; vLLM is disabled. The GPU watchdog monitors total memory across NVIDIA devices and terminates this task above 30,000 MiB.

## Results

The actual evaluation, reward history, optimizer step count and peak process allocation are recorded in `runs/grpo-qwen05b-01/metrics.json`. On the 8 held-out examples, exact-match was 5/8 (62.5%) before and after training: the measured change was 0 percentage points. This small experiment did not improve the held-out score.

## Limitations

This is a small synthetic arithmetic systems demonstration, not a reasoning benchmark. It uses one seed, one split, a pretrained model and a simple exact-match reward. Exact-match requires the explicit answer tag. Any observed change is limited to this evaluation set.

## Installation and reproduction

See `reproduction.md`. Model weights are cached outside the project; only the small LoRA adapter and run artifacts are retained in the project folder.

## References and attribution

See `sources.md` for TRL, PEFT, Qwen model and license sources.
