# Reproduction

1. Create `.venv-uv` with Python 3.12 using `uv venv .venv-uv --python 3.12`.
2. Install the pinned CUDA wheels: `uv pip install --python .venv-uv/bin/python torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128`.
3. Install the remaining pinned packages from `requirements.txt`: Transformers 4.51.3, TRL 0.18.2, PEFT 0.15.2, Accelerate 1.6.0, Datasets 3.5.0, PyArrow 19.0.1, NumPy 1.26.4, Matplotlib 3.11.2, Pillow 11.3.0.
4. Ensure the exact model revision in `environment.json` is available in the local Hugging Face cache. Model weights are not copied into this project.
5. Set `CUDA_VISIBLE_DEVICES=1` to select the RTX 3090 and run `src/run_guarded.sh`.
6. The run uses 16 synthetic training examples and 8 held-out examples, seed 42, 2 generations, 3 epochs, LoRA rank 8, no vLLM and a 64-token completion limit.
7. Inspect the selected run's metrics, adapter, generation examples, training state, and logs. Use a new `GRPO_RUN_ID` for any new experiment; do not overwrite the recorded run.
