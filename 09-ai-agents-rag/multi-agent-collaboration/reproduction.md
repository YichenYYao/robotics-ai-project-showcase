# Reproduction

1. Install Python 3.12 and the packages listed in `requirements.txt` in a project environment.
2. Place the exact Qwen2.5-0.5B-Instruct snapshot revision from `configs/task.json` in the Hugging Face cache. The run is offline and refuses to fetch weights.
3. Run `python src/run_collaboration.py --run-id agent-collaboration-run-01` from the project directory. The script refuses to overwrite an existing run; use a new ID to repeat.
4. Run `python src/create_visuals.py` to create evidence cards from the saved trace. The published video is a static montage; reproduce it with the saved `media/video-frames/slides.ffconcat` and an H.264-capable FFmpeg build.

The recorded run used the pre-existing CPU-only environment from `09-ai-agents-rag/langgraph-mcp-agent/.venv` on the GMU workstation. The workflow loaded the cached Qwen checkpoint locally, exposed no CUDA device, and used at most four CPU threads. No API credentials or network inference were used.
