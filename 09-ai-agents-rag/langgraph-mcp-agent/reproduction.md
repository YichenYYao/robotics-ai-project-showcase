# Reproduction

## Environment

- GMU workstation, Linux x86_64, Python 3.12.16.
- Project-local virtual environment; CPU-only PyTorch 2.15.0+cpu; four CPU threads.
- Tested packages: see `runs/agent-03/pip-freeze.txt`.
- Public model: `Qwen/Qwen2.5-0.5B-Instruct`, snapshot `7ae557604adf67be50417f59c2c2f167def9a775`.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
```

Download the model snapshot using `huggingface_hub.snapshot_download`, then export its returned local directory as `MODEL_DIR`. Model weights are intentionally excluded from this repository.

## Run

```bash
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PORTFOLIO_MODEL_REVISION=7ae557604adf67be50417f59c2c2f167def9a775
.venv/bin/python src/agent_contextfix.py --model-dir "$MODEL_DIR" --out runs/new-run
```

The output directory must not already exist. The agent launches its MCP server as a local subprocess over stdio. It checks the copied fixture in `data/case-study/`; it does not rerun CARLA. Inspect `execution-trace.json` for the planner output, fallback flag, tool results and measured node times. A valid core audit requires three successful MCP tools. The accepted run is `runs/agent-05-contextfix/`; it generated three native function calls with the exact configured run ID and used no fallback. Earlier `agent-03` and `agent-04-structured` traces preserve two rejected plans that used the guarded fallback.

## Media

`src/render_native_tool_result.py` creates the 1920×1080 panel from the accepted `agent-05-contextfix` trace. `src/build_demo_native.sh` combines the five earlier workflow/evaluation panels and the accepted native-call panel into an 18-second H.264 slideshow at 30 FPS. The demo is a static result replay from actual traces, not a screen recording. `src/render_media.py` and `media/demo.mp4` preserve the original five-panel fallback-era demonstration.
