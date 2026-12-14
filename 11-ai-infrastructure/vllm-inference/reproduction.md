# Reproduction

1. Use the workstation's recorded Isaac Lab Python environment or recreate a compatible CUDA-enabled environment from `environment.json`.
2. Ensure the pinned Qwen2.5-0.5B-Instruct revision is present in the local Hugging Face cache.
3. Check that physical RTX 3090 index 1 has at least 12000 MiB free. The guard refuses to launch below that threshold.
4. Run `bash src/run_guarded.sh`. It pins CUDA visibility to the 3090, binds the API to loopback, caps the PyTorch allocator, runs one warm-up plus 12 measured requests, and shuts down the server.
5. Inspect the canonical `results/gmu-3090-transformers-run-04/benchmark.json`, `guard.log`, and `server.log`.

The canonical accepted dataset is `results/gmu-3090-transformers-run-04/`. Run 01 is preserved as a failed dependency probe and has no benchmark JSON; Run 02 and Run 03 are successful repeats. Rebuild screenshots with `python src/render_media.py`; create the 18-second static evidence-card video with `bash src/build_video.sh`.

The watchdog terminates only the portfolio server/client child processes. It does not signal unrelated GPU processes.
