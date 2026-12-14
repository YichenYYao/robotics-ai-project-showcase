# Qwen GPU Inference API and Concurrency Benchmark

## Overview

A small local text generation service exposes an OpenAI-shaped chat completion endpoint and streams generated text. The benchmark evaluates four fixed 16-token requests at concurrency levels 1, 2, and 4. It uses Transformers with FastAPI as the supported alternative inference stack; it is not vLLM.

## Technology and execution mode

Qwen2.5-0.5B-Instruct, Hugging Face Transformers, PyTorch, FastAPI, Uvicorn, Python, CUDA. This is pretrained-model inference, not model training and not a vLLM run. The service binds only to `127.0.0.1`.

## Architecture and implementation

`src/server.py` loads the cached model in FP16 and serves `/v1/models`, `/v1/chat/completions`, and `/health`. `src/benchmark_client.py` sends actual streamed API requests and records observed time to first content, request latency, generated tokens per second, and aggregate throughput. A lock serializes model generation so concurrent requests measure queueing behavior without oversubscribing GPU memory.

## Experimental setup

The workstation run is pinned to physical GPU index 1 (RTX 3090), has a PyTorch per-process allocator cap of 15% of that card (3,686 MiB), and uses a watchdog that stops only this service if free VRAM drops below 8192 MiB, the process peak allocation/reservation exceeds 4096 MiB, or total runtime exceeds 600 seconds. The 5090 is not used. Exact versions and raw measurements are in `environment.json` and `results/`.

## Results

Run 04 completed 12 measured requests plus one warm-up. Peak PyTorch allocated/reserved memory was 962/1016 MiB. At concurrency 1/2/4, aggregate throughput was 53.65/56.70/62.43 generated tokens/s; mean client-observed time to first content was 56/272/422 ms; p95 request latency was 339/586/1024 ms. Lowest sampled RTX 3090 free memory during the run was 14,430 MiB, above the 8,192 MiB guard floor. See `metrics.json` and the raw files under `results/` for all values.

Six 1920×1080 evidence cards show the actual request output, API trace, measured concurrency metrics, and watchdog samples. `media/demo.mp4` is an 18-second H.264 montage that holds each evidence card for three seconds; it is a static results presentation, not a live screen recording.

## Limitations

This uses Transformers plus FastAPI as an alternative inference stack; it is not vLLM and does not implement dynamic batching or a production OpenAI server. It is a local single-process demonstration. The concurrency benchmark is only four requests per concurrency level. Time to first content is measured from the client observing the first streamed content event. Other users' GPU jobs ran concurrently, so free-memory samples fluctuate independently of this process.

## Installation and reproduction

Use the recorded workstation environment or install compatible versions listed in `environment.json`. The model must be available in the local Hugging Face cache. From the project directory run `bash src/run_guarded.sh`. The service is local-only and the script refuses to start when the RTX 3090 has less than 12000 MiB free. `python src/render_media.py` rebuilds the data-driven evidence cards; `bash src/build_video.sh` creates the disclosed static montage with FFmpeg.

## References and attribution

See [`sources.md`](sources.md). Model weights remain in the workstation cache and are not included in the project.
