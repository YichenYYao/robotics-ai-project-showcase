# Reproduction

1. Create this project's isolated Python 3.12 environment with `uv venv .venv-uv --python 3.12`.
2. Install the compatible PyTorch and torchvision wheels: `uv pip install --python .venv-uv/bin/python torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128`.
3. Clone the official SAM 2 repository at the revision in `environment.json`, then run `SAM2_BUILD_CUDA=0 uv pip install --python .venv-uv/bin/python -e upstream/sam2` and `uv pip install --python .venv-uv/bin/python -r requirements.txt`. The optional CUDA extension is not used by image prompting. The model config is resolved from the pinned package as `configs/sam2.1/sam2.1_hiera_b+.yaml`; a copy is kept in this project under `configs/` for inspection.
4. Download the official `sam2.1_hiera_base_plus.pt` checkpoint from the URL in `environment.json` and verify its recorded SHA-256.
5. Set `CUDA_VISIBLE_DEVICES=1` to use the RTX 3090 on this workstation.
6. Run `src/run_guarded.sh`. It watches aggregate GPU memory across all NVIDIA devices, terminates this process above 30,000 MiB, and applies a bounded timeout.
7. Inspect `metrics.json`, `results/prompt-sequence.json`, `results/vehicle-mask.png`, `logs/`, and `media/`.

The source image is the CARLA simulator frame identified in `sources.md`. All coordinates are integer pixel locations in the image's top-left-origin coordinate system. No dataset training or fine-tuning is performed.
