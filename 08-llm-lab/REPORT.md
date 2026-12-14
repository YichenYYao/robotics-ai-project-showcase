# LLM Lab — Project Report

**Evidence in this category:** 3 project(s), 18 embedded screenshot(s), 3 MP4 demo video(s), plus source code, result data, and reproduction notes. A completed evidence package means the stated experiment and its records are present; it does not imply broad generalization or robust real-world performance.

## Skills demonstrated

Small character-level GPT pretraining, Qwen PEFT/LoRA fine-tuning on engineering commands, and a small reward-based GRPO experiment with held-out evaluation.

## Mini GPT Character-Level Pretraining

**Execution mode:** Training from Scratch.  
**Software / models:** Python 3.12.3, PyTorch 2.15.0+cpu, NumPy 2.5.5, Matplotlib 3.6.3, Pillow 10.2.0, GStreamer 1.24.2.

### What was run

Original implementation of a 3-layer, 4-head character-level decoder-only Transformer with 96-dimensional embeddings, a causal mask, weight-tied token/output weights, AdamW, gradient clipping, and autoregressive sampling. No pretrained model weights were used.

### Results

A 350k-parameter decoder-only Transformer trained from random initialization on 1.1M Shakespeare characters using CPU-only PyTorch.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `final_test_loss_chunk_mean` | 2.2005 |
| `final_train_loss` | 2.1627 |
| `final_test_loss_estimate` | 2.201 |
| `initial_train_loss` | 4.1939 |
| `initial_test_loss_estimate` | 4.1914 |
| `final_validation_loss` | 2.2054 |
| `final_test_bits_per_character` | 3.1747 |
| `training_steps` | 800 |

**Limitations:** Small single-seed character-level run; contiguous split can shift play/style distributions; only 800 updates and 350,304 parameters; outputs do not establish general language understanding. Demo is a time-compressed slide reel of actual saved results, not a live training screen recording.

### Result charts

![Mini GPT Character-Level Pretraining: 01 model architecture](mini-gpt/media/charts/01-model-architecture.png)

<sub>01 model architecture</sub>

![Mini GPT Character-Level Pretraining: 02 training loss](mini-gpt/media/charts/02-training-loss.png)

<sub>02 training loss</sub>

### Screenshots

![Measured train, validation, and held-out test batch cross-entropy at 0 and every 100 optimizer updates; no smoothing.](mini-gpt/media/screenshots/02-training-loss.png)

<sub>Measured train, validation, and held-out test batch cross-entropy at 0 and every 100 optimizer updates; no smoothing.</sub>

![Attention probabilities from the trained checkpoint, final decoder layer, head 0, prompt “ROMEO:”; future positions are causally masked.](mini-gpt/media/screenshots/04-attention-heatmap.png)

<sub>Attention probabilities from the trained checkpoint, final decoder layer, head 0, prompt “ROMEO:”; future positions are causally masked.</sub>

### Demo video

[![Open Mini GPT Character-Level Pretraining demo video](mini-gpt/media/screenshots/02-training-loss.png)](mini-gpt/media/demo.mp4)

[Open or download the MP4 demo](mini-gpt/media/demo.mp4)

**Project files:** [README](mini-gpt/README.md) · [Technical notes](mini-gpt/technical-notes.md) · [Source code](mini-gpt/src) · [Project metadata](mini-gpt/project.json) · [Raw metrics](mini-gpt/metrics.json).

## Qwen LoRA for Robot Command Labels

**Execution mode:** Fine-tuning.  
**Software / models:** torch==2.11.0, transformers==5.26.0, peft==0.22.0, accelerate==1.16.0, safetensors==0.8.0.

### What was run

The same cached Qwen checkpoint and held-out commands are evaluated before and after training. The assistant target tokens contribute to the causal language-model loss. The video is an edited slideshow of saved predictions and training loss, with each card held for two seconds.

### Results

CPU PEFT fine-tuning used 36 examples, 24 optimizer updates and 540,672 trainable parameters. Exact matches on six independent held-out commands improved from 4/6 to 6/6. Both changed predictions were NAVIGATE examples.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `baseline_exact_match` | 4 |
| `adapter_exact_match` | 6 |
| `train_examples` | 36 |
| `test_examples` | 6 |
| `optimizer_steps` | 24 |
| `trainable_parameters` | 540672 |

**Limitations:** Only six test examples over three labels. The demonstration measures a small controlled evaluation with no broad generalization claim.

### Screenshots

![The logarithmic plot shows all 24 training losses.](qwen-lora/media/screenshots/02-training-loss.png)

<sub>The logarithmic plot shows all 24 training losses.</sub>

![Exact matches rise from four to six on the same held-out set.](qwen-lora/media/screenshots/01-exact-match.png)

<sub>Exact matches rise from four to six on the same held-out set.</sub>

### Demo video

[![Open Qwen LoRA for Robot Command Labels demo video](qwen-lora/media/screenshots/02-training-loss.png)](qwen-lora/media/demo.mp4)

[Open or download the MP4 demo](qwen-lora/media/demo.mp4)

**Project files:** [README](qwen-lora/README.md) · [Technical notes](qwen-lora/technical-notes.md) · [Source code](qwen-lora/src) · [Project metadata](qwen-lora/project.json) · [Raw metrics](qwen-lora/metrics.json).

## Qwen GRPO Arithmetic Fine-tuning

**Execution mode:** Fine-tuning / Training.  
**Software / models:** Python 3.12.3, PyTorch 2.7.1+cu128, Transformers 4.51.3, TRL 0.18.2, PEFT 0.15.2, Accelerate 1.6.0, Datasets 3.5.0, Qwen2.5-0.5B-Instruct.

### What was run

TRL GRPOTrainer samples two completions for each prompt. A deterministic reward scores exact integer answers and a small formatting bonus. LoRA rank 8 adapters receive the updates while the pretrained base model remains frozen.

### Results

Executed 24 GRPO optimizer updates on Qwen2.5-0.5B-Instruct using an exact arithmetic reward. Held-out exact-match was 5/8 both before and after; no gain was measured.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `baseline_eval.accuracy` | 0.625 |
| `post_grpo_eval.accuracy` | 0.625 |
| `accuracy_delta` | 0 |
| `gpu_peak_allocated_mib` | 1487 |
| `train_examples` | 16 |
| `heldout_examples` | 8 |
| `num_generations` | 2 |
| `optimizer_steps` | 24 |

**Limitations:** Small synthetic arithmetic set and one seed; this is a systems demonstration, not a reasoning benchmark.; One held-out split; no significance claim.; Training uses a pretrained Qwen model with LoRA, not from-scratch pretraining.; Evaluation exact-match requires the explicit <answer> tag.; No held-out exact-match improvement was measured: 5/8 before and after.; The held-out split contains only eight arithmetic expressions and one seed; no statistical significance or broad reasoning capability is established.; Exact match requires the explicit <answer> integer tag.

### Result charts

![Qwen GRPO Arithmetic Fine-tuning: reward loss](grpo-reasoning/media/charts/reward-loss.png)

<sub>reward loss</sub>

![Qwen GRPO Arithmetic Fine-tuning: heldout evaluation](grpo-reasoning/media/charts/heldout-evaluation.png)

<sub>heldout evaluation</sub>

### Screenshots

![The actual deterministic exact-answer reward function used during GRPO training.](grpo-reasoning/media/screenshots/02-verifier-reward.png)

<sub>The actual deterministic exact-answer reward function used during GRPO training.</sub>

![TRL loss and mean verifier reward recorded for all 24 optimizer updates.](grpo-reasoning/media/screenshots/03-training-curves.png)

<sub>TRL loss and mean verifier reward recorded for all 24 optimizer updates.</sub>

### Demo video

[![Open Qwen GRPO Arithmetic Fine-tuning demo video](grpo-reasoning/media/screenshots/02-verifier-reward.png)](grpo-reasoning/media/demo.mp4)

[Open or download the MP4 demo](grpo-reasoning/media/demo.mp4)

**Project files:** [README](grpo-reasoning/README.md) · [Technical notes](grpo-reasoning/technical-notes.md) · [Source code](grpo-reasoning/src) · [Project metadata](grpo-reasoning/project.json) · [Raw metrics](grpo-reasoning/metrics.json).

---

Results are tied to the stated implementation mode and test scope. Simulation, public-dataset replay, pretrained inference, fine-tuning, and training from scratch are distinct claims; use the project documentation and source records to interpret each one.
