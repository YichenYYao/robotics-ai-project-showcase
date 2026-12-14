# LLM Lab — Category Report

**Evidence package:** 3 completed project(s), 18 indexed screenshot(s), and 3 representative demo video(s). Completion means the source, results, documentation, and evidence were collected for the stated scope; it does not mean every learned policy achieved robust performance.

## Demonstrated capabilities

Small character-level GPT pretraining, Qwen PEFT/LoRA fine-tuning on engineering commands, and a small reward-based GRPO experiment with held-out evaluation.

## Project records

### Mini GPT Character-Level Pretraining

- **Execution mode:** Training from Scratch.
- **Technologies:** Python 3.12.3, PyTorch 2.15.0+cpu, NumPy 2.5.5, Matplotlib 3.6.3, Pillow 10.2.0, GStreamer 1.24.2.
- **Implementation:** Original implementation of a 3-layer, 4-head character-level decoder-only Transformer with 96-dimensional embeddings, a causal mask, weight-tied token/output weights, AdamW, gradient clipping, and autoregressive sampling. No pretrained model weights were used.
- **Measured result:** A 350k-parameter decoder-only Transformer trained from random initialization on 1.1M Shakespeare characters using CPU-only PyTorch.
- **Limitations:** Small single-seed character-level run; contiguous split can shift play/style distributions; only 800 updates and 350,304 parameters; outputs do not establish general language understanding. Demo is a time-compressed slide reel of actual saved results, not a live training screen recording.
- **Evidence:** [README](mini-gpt/README.md) · [Technical notes](mini-gpt/technical-notes.md) · [Source code](mini-gpt/src) · [Metadata](mini-gpt/project.json) · [Metrics](mini-gpt/metrics.json) · [Demo video](mini-gpt/media/demo.mp4) · [Screenshots](mini-gpt/media/screenshots/).

### Qwen LoRA for Robot Command Labels

- **Execution mode:** Fine-tuning.
- **Technologies:** torch==2.11.0, transformers==5.26.0, peft==0.22.0, accelerate==1.16.0, safetensors==0.8.0.
- **Implementation:** The same cached Qwen checkpoint and held-out commands are evaluated before and after training. The assistant target tokens contribute to the causal language-model loss. The video is an edited slideshow of saved predictions and training loss, with each card held for two seconds.
- **Measured result:** CPU PEFT fine-tuning used 36 examples, 24 optimizer updates and 540,672 trainable parameters. Exact matches on six independent held-out commands improved from 4/6 to 6/6. Both changed predictions were NAVIGATE examples.
- **Limitations:** Only six test examples over three labels. The demonstration measures a small controlled evaluation with no broad generalization claim.
- **Evidence:** [README](qwen-lora/README.md) · [Technical notes](qwen-lora/technical-notes.md) · [Source code](qwen-lora/src) · [Metadata](qwen-lora/project.json) · [Metrics](qwen-lora/metrics.json) · [Demo video](qwen-lora/media/demo.mp4) · [Screenshots](qwen-lora/media/screenshots/).

### Qwen GRPO Arithmetic Fine-tuning

- **Execution mode:** Fine-tuning / Training.
- **Technologies:** Python 3.12.3, PyTorch 2.7.1+cu128, Transformers 4.51.3, TRL 0.18.2, PEFT 0.15.2, Accelerate 1.6.0, Datasets 3.5.0, Qwen2.5-0.5B-Instruct.
- **Implementation:** TRL GRPOTrainer samples two completions for each prompt. A deterministic reward scores exact integer answers and a small formatting bonus. LoRA rank 8 adapters receive the updates while the pretrained base model remains frozen.
- **Measured result:** Executed 24 GRPO optimizer updates on Qwen2.5-0.5B-Instruct using an exact arithmetic reward. Held-out exact-match was 5/8 both before and after; no gain was measured.
- **Limitations:** Small synthetic arithmetic set and one seed; this is a systems demonstration, not a reasoning benchmark.; One held-out split; no significance claim.; Training uses a pretrained Qwen model with LoRA, not from-scratch pretraining.; Evaluation exact-match requires the explicit <answer> tag.; No held-out exact-match improvement was measured: 5/8 before and after.; The held-out split contains only eight arithmetic expressions and one seed; no statistical significance or broad reasoning capability is established.; Exact match requires the explicit <answer> integer tag.
- **Evidence:** [README](grpo-reasoning/README.md) · [Technical notes](grpo-reasoning/technical-notes.md) · [Source code](grpo-reasoning/src) · [Metadata](grpo-reasoning/project.json) · [Metrics](grpo-reasoning/metrics.json) · [Demo video](grpo-reasoning/media/demo.mp4) · [Screenshots](grpo-reasoning/media/screenshots/).

## Reproduction and interpretation

Use the linked project README and `reproduction.md` for the exact commands and pinned dependencies. The project metadata records execution mode, environment, sources, and licensing notes. Pretrained inference, fine-tuning, open-source reproduction, and custom implementation are labeled separately; do not infer real-hardware validation from simulation results.
