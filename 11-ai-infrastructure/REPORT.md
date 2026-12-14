# AI Infrastructure — Category Report

**Evidence package:** 3 completed project(s), 16 indexed screenshot(s), and 3 representative demo video(s). Completion means the source, results, documentation, and evidence were collected for the stated scope; it does not mean every learned policy achieved robust performance.

## Demonstrated capabilities

Concurrent local inference service benchmarking, CPU dynamic INT8 comparison under fixed generation conditions, and Dockerized FastAPI inference with Prometheus monitoring.

## Project records

### Qwen2.5-0.5B Streaming Inference Service

- **Execution mode:** Custom Implementation; Pretrained Model Inference.
- **Technologies:** Python 3.12.16, PyTorch 2.11.0+cu130, Transformers 5.10.4, FastAPI 0.139.2, Uvicorn 0.29.0, CUDA 13.0, FFmpeg 6.1.1.
- **Implementation:** A serialized generation lock protects the shared GPU. The server streams TextIteratorStreamer output as SSE. The client measures first-content time, end-to-end latency, generated tokens/s, and requests/s. A separate shell watchdog monitors physical GPU 1 free memory and PyTorch peak allocated/reserved bytes.
- **Measured result:** A local streamed chat API serves Qwen2.5-0.5B-Instruct and measures throughput, first-content latency, request latency, and GPU memory under bounded concurrency.
- **Limitations:** This uses Transformers and FastAPI, not vLLM.; Only four requests were measured at each concurrency level.; Requests are serialized; continuous batching is not implemented.; The model is a small pretrained instruction model; no training or quality evaluation is included.; The demo video is an 18-second static evidence-card montage, not a live screen recording.; Shared GPU jobs cause fluctuations in whole-card free-memory readings.
- **Evidence:** [README](vllm-inference/README.md) · [Technical notes](vllm-inference/technical-notes.md) · [Source code](vllm-inference/src) · [Metadata](vllm-inference/project.json) · [Metrics](vllm-inference/metrics.json) · [Demo video](vllm-inference/media/demo.mp4) · [Screenshots](vllm-inference/media/screenshots/).

### Qwen FP32 vs Dynamic INT8 on CPU

- **Execution mode:** Custom Implementation / Pretrained Model Inference.
- **Technologies:** torch==2.11.0, transformers==5.26.0.
- **Implementation:** The same Qwen model is warmed up, then tested on four prompts with exactly 16 generated tokens per prompt. The INT8 run converts 168 attention and MLP linear layers with the PyTorch x86 dynamic quantization backend. The benchmark times the generation call and independently measures the prefill forward pass. The video is a slideshow of the benchmark outputs.
- **Measured result:** Qwen serialized state shrank from 1,884.69 to 861.06 MiB. Fixed-length throughput rose from 11.60 to 21.15 generated tokens/s. Both modes matched 3/4 expected keywords.
- **Limitations:** Serialized state size does not measure process RAM. Standalone prefill does not measure end-to-end time to first token. Four keyword checks are a narrow output test.
- **Evidence:** [README](llm-quantization/README.md) · [Technical notes](llm-quantization/technical-notes.md) · [Source code](llm-quantization/src) · [Metadata](llm-quantization/project.json) · [Metrics](llm-quantization/metrics.json) · [Demo video](llm-quantization/media/demo.mp4) · [Screenshots](llm-quantization/media/screenshots/).

### Dockerized Qwen Inference and Prometheus Monitoring

- **Execution mode:** Custom Implementation / Pretrained Model Inference / Docker Deployment.
- **Technologies:** Docker Engine 29.9.3, Docker Compose 5.7.0, FastAPI 0.115.12, Prometheus 3.2.1, PyTorch 2.15.0+cpu, Transformers 4.57.6, Qwen2.5-0.5B-Instruct.
- **Implementation:** A single-worker FastAPI service loads the cached model on CPU, applies a fixed generation cap, and exports Prometheus counters, a latency histogram, and CPU/RAM gauges. Docker Compose caps the app at 2 CPU cores and 4 GiB RAM and Prometheus at 0.5 CPU and 512 MiB. Both ports bind to loopback.
- **Measured result:** A Dockerized CPU-only Qwen2.5-0.5B-Instruct API and Prometheus monitor ran successfully. Prometheus target up=1; three sequential 16-token requests averaged 10.07 tokens/s at 1.597 s, while two concurrent requests averaged 3.408 s each. Peak inference-container usage was 175.4% CPU and 3.097/4 GiB memory. No GPU was used.
- **Limitations:** Only three sequential and two concurrent 16-token benchmark requests; not a capacity test.; A separate 64-token probe was used for resource sampling.; Output quality was not evaluated and 16-token outputs are truncated.; TTFT and external process RAM peak were not measured.; Demo is a static replay of authentic service and monitoring results.; Containers were stopped after capture; the locally built image remains on the workstation.
- **Evidence:** [README](docker-deployment-monitoring/README.md) · [Technical notes](docker-deployment-monitoring/technical-notes.md) · [Source code](docker-deployment-monitoring/src) · [Metadata](docker-deployment-monitoring/project.json) · [Metrics](docker-deployment-monitoring/metrics.json) · [Demo video](docker-deployment-monitoring/media/demo.mp4) · [Screenshots](docker-deployment-monitoring/media/screenshots/).

## Reproduction and interpretation

Use the linked project README and `reproduction.md` for the exact commands and pinned dependencies. The project metadata records execution mode, environment, sources, and licensing notes. Pretrained inference, fine-tuning, open-source reproduction, and custom implementation are labeled separately; do not infer real-hardware validation from simulation results.
