# Docker Qwen Inference and Prometheus Monitoring

## Overview

A CPU-only Qwen2.5-0.5B-Instruct API runs in a resource-limited Docker container. A separate Prometheus container scrapes request, token, latency, host CPU and RAM metrics. The model is mounted read-only from the workstation’s existing public-model cache and is not copied into the image or portfolio.

## Technical Objectives

- Serve actual pretrained-model inference through FastAPI.
- Package the service with Docker Compose and explicit CPU/memory limits.
- Expose Prometheus metrics and verify that Prometheus scrapes the live service.
- Benchmark fixed-length generation sequentially and at small concurrency.

## Technology Stack

Docker 29.9.3, Docker Compose 5.7.0, Python 3.12, CPU PyTorch 2.15.0, Transformers 4.57.6, FastAPI 0.115.12, Prometheus 3.2.1, Qwen2.5-0.5B-Instruct.

## System Architecture

`127.0.0.1:18080` exposes `/healthz`, `/generate`, `/metrics` and FastAPI’s `/docs`. Prometheus runs on `127.0.0.1:19090` and scrapes the inference container every two seconds. Both are in a project-specific Compose network. The inference container is capped at two CPU cores and 4 GiB RAM; Prometheus is capped at half a CPU and 512 MiB. The app has no GPU access. Ports bind to loopback only.

## Implementation Details

- `src/app.py`: loads the pinned cached Qwen snapshot locally, runs CPU inference, and exports counters/histograms/gauges.
- `src/benchmark.py`: sends three sequential and two concurrent requests with an identical prompt and 16-token output cap; saves raw outputs and timing.
- `Dockerfile`, `compose.yaml`, `prometheus.yml`: image and monitoring deployment.
- `results/benchmark.json`, `results/prometheus-summary.json`, `results/resource-samples-clean.csv`: measured responses, scrape values and Docker resource samples.

## Experimental Setup

Executed on the GMU workstation in CPU-only containers. The Qwen model cache repository was mounted read-only. Test generation used batch size 1 and a fixed 13-token prompt, with 16 new tokens for the five-request benchmark. A separate 64-token request ran during 10 seconds of Docker resource sampling. Model revision and runtime configuration are saved in `results/runtime.json`.

## Results

The service returned healthy, the OpenAPI document listed all three API routes, and Prometheus reported `up=1`. It observed six successful requests and 144 generated tokens. Three sequential requests averaged 10.07 tokens/s and 1.597 s per request; two concurrent requests averaged 3.408 s latency each. Ten one-second polling intervals produced 20 container observations. They reached a peak of 175.4% CPU (about 1.75 of the two allocated cores) and 3.097 GiB of the 4 GiB memory limit. A Prometheus sample recorded 8.3% host CPU and 7.6% host RAM. No GPU was used.

The 16-token outputs are deliberately short and often end mid-explanation; answer quality was not evaluated. The concurrent sample is only two simultaneous requests and is not a throughput-capacity claim.

## Limitations

- Only a small CPU benchmark was run; no GPU, batching, long-context or sustained-load evaluation was performed.
- The exact serialized model checkpoint size, RAM peak from an external system monitor, and TTFT were not measured. Docker memory is reported as container usage; request latency includes prefill and generation.
- The demo is a static panel replay produced from real API, Prometheus and Docker stats output, not a screen recording.
- The Prometheus image is pinned to v3.2.1; long-term storage, authentication and TLS are not configured because ports are loopback-only for this local demo.

## Installation and Reproduction

The project needs Docker Engine with Compose and the public Qwen snapshot already available locally. Follow [reproduction.md](reproduction.md). No system configuration, driver, or firewall changes were made. The first container startup exposed a broken snapshot-only bind mount because HF snapshot files link into the model repository’s `blobs/` directory. The project now mounts only that model’s repository cache read-only, preserving those links; the successful run is `deploy-run-01`.

## References and Attribution

- Qwen2.5-0.5B-Instruct, Apache-2.0: <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct>.
- FastAPI, MIT: <https://github.com/fastapi/fastapi>.
- Prometheus, Apache-2.0: <https://github.com/prometheus/prometheus>.
- Docker Compose: <https://docs.docker.com/compose/>.
- PyTorch, BSD-style: <https://pytorch.org/>.
