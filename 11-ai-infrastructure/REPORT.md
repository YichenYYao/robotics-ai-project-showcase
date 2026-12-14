# AI Infrastructure — Project Report

**Evidence in this category:** 3 project(s), 16 embedded screenshot(s), 3 MP4 demo video(s), plus source code, result data, and reproduction notes. A completed evidence package means the stated experiment and its records are present; it does not imply broad generalization or robust real-world performance.

## Skills demonstrated

Concurrent local inference service benchmarking, CPU dynamic INT8 comparison under fixed generation conditions, and Dockerized FastAPI inference with Prometheus monitoring.

## Qwen2.5-0.5B Streaming Inference Service

**Execution mode:** Custom Implementation; Pretrained Model Inference.  
**Software / models:** Python 3.12.16, PyTorch 2.11.0+cu130, Transformers 5.10.4, FastAPI 0.139.2, Uvicorn 0.29.0, CUDA 13.0, FFmpeg 6.1.1.

### What was run

A serialized generation lock protects the shared GPU. The server streams TextIteratorStreamer output as SSE. The client measures first-content time, end-to-end latency, generated tokens/s, and requests/s. A separate shell watchdog monitors physical GPU 1 free memory and PyTorch peak allocated/reserved bytes.

### Results

A local streamed chat API serves Qwen2.5-0.5B-Instruct and measures throughput, first-content latency, request latency, and GPU memory under bounded concurrency.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `concurrency_groups.trial1.mean_request_latency_seconds` | 0.2978 |
| `concurrency_groups.trial2.mean_request_latency_seconds` | 0.5009 |
| `concurrency_groups.trial3.mean_request_latency_seconds` | 0.6348 |
| `torch_peak_allocated_mib` | 962.0103 |
| `torch_peak_reserved_mib` | 1016 |
| `max_new_tokens` | 16 |
| `concurrency_groups.trial1.aggregate_generated_tokens_per_second` | 53.6527 |
| `concurrency_groups.trial1.p95_request_latency_seconds` | 0.3391 |

**Limitations:** This uses Transformers and FastAPI, not vLLM.; Only four requests were measured at each concurrency level.; Requests are serialized; continuous batching is not implemented.; The model is a small pretrained instruction model; no training or quality evaluation is included.; The demo video is an 18-second static evidence-card montage, not a live screen recording.; Shared GPU jobs cause fluctuations in whole-card free-memory readings.

### Result charts

![Qwen2.5-0.5B Streaming Inference Service: throughput](vllm-inference/media/charts/throughput.png)

<sub>throughput</sub>

![Qwen2.5-0.5B Streaming Inference Service: latency](vllm-inference/media/charts/latency.png)

<sub>latency</sub>

### Screenshots

![Actual model text and client-measured first-content time from a preserved API request.](vllm-inference/media/screenshots/02-streamed-model-response.png)

<sub>Actual model text and client-measured first-content time from a preserved API request.</sub>

![Runtime overview generated from the measured workstation environment and the RTX 3090 inference run.](vllm-inference/media/screenshots/01-runtime-and-gpu.png)

<sub>Runtime overview generated from the measured workstation environment and the RTX 3090 inference run.</sub>

### Demo video

[![Open Qwen2.5-0.5B Streaming Inference Service demo video](vllm-inference/media/screenshots/02-streamed-model-response.png)](vllm-inference/media/demo.mp4)

[Open or download the MP4 demo](vllm-inference/media/demo.mp4)

**Project files:** [README](vllm-inference/README.md) · [Technical notes](vllm-inference/technical-notes.md) · [Source code](vllm-inference/src) · [Project metadata](vllm-inference/project.json) · [Raw metrics](vllm-inference/metrics.json).

## Qwen FP32 vs Dynamic INT8 on CPU

**Execution mode:** Custom Implementation / Pretrained Model Inference.  
**Software / models:** torch==2.11.0, transformers==5.26.0.

### What was run

The same Qwen model is warmed up, then tested on four prompts with exactly 16 generated tokens per prompt. The INT8 run converts 168 attention and MLP linear layers with the PyTorch x86 dynamic quantization backend. The benchmark times the generation call and independently measures the prefill forward pass. The video is a slideshow of the benchmark outputs.

### Results

Qwen serialized state shrank from 1,884.69 to 861.06 MiB. Fixed-length throughput rose from 11.60 to 21.15 generated tokens/s. Both modes matched 3/4 expected keywords.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `FP32.mean_latency_s` | 1.3795 |
| `Dynamic INT8.mean_latency_s` | 0.7565 |
| `FP32.tokens_per_second` | 11.5983 |
| `FP32.mean_prefill_s` | 0.1331 |
| `Dynamic INT8.tokens_per_second` | 21.1509 |
| `Dynamic INT8.mean_prefill_s` | 0.0692 |
| `FP32.serialized_state_mib` | 1885 |
| `FP32.expected_word_hits` | 3 |

**Limitations:** Serialized state size does not measure process RAM. Standalone prefill does not measure end-to-end time to first token. Four keyword checks are a narrow output test.

### Result charts

![Qwen FP32 vs Dynamic INT8 on CPU: mean local first token s](llm-quantization/media/charts/mean-local-first-token-s.png)

<sub>mean local first token s</sub>

![Qwen FP32 vs Dynamic INT8 on CPU: peak sampled inference rss mib](llm-quantization/media/charts/peak-sampled-inference-rss-mib.png)

<sub>peak sampled inference rss mib</sub>

### Screenshots

![Serialized state size is compared in MiB.](llm-quantization/media/screenshots/01-serialized-state-mib.png)

<sub>Serialized state size is compared in MiB.</sub>

![Throughput uses exactly 16 generated tokens per prompt.](llm-quantization/media/screenshots/02-tokens-per-second.png)

<sub>Throughput uses exactly 16 generated tokens per prompt.</sub>

### Demo video

[![Open Qwen FP32 vs Dynamic INT8 on CPU demo video](llm-quantization/media/screenshots/01-serialized-state-mib.png)](llm-quantization/media/demo.mp4)

[Open or download the MP4 demo](llm-quantization/media/demo.mp4)

**Project files:** [README](llm-quantization/README.md) · [Technical notes](llm-quantization/technical-notes.md) · [Source code](llm-quantization/src) · [Project metadata](llm-quantization/project.json) · [Raw metrics](llm-quantization/metrics.json).

## Dockerized Qwen Inference and Prometheus Monitoring

**Execution mode:** Custom Implementation / Pretrained Model Inference / Docker Deployment.  
**Software / models:** Docker Engine 29.9.3, Docker Compose 5.7.0, FastAPI 0.115.12, Prometheus 3.2.1, PyTorch 2.15.0+cpu, Transformers 4.57.6, Qwen2.5-0.5B-Instruct.

### What was run

A single-worker FastAPI service loads the cached model on CPU, applies a fixed generation cap, and exports Prometheus counters, a latency histogram, and CPU/RAM gauges. Docker Compose caps the app at 2 CPU cores and 4 GiB RAM and Prometheus at 0.5 CPU and 512 MiB. Both ports bind to loopback.

### Results

A Dockerized CPU-only Qwen2.5-0.5B-Instruct API and Prometheus monitor ran successfully. Prometheus target up=1; three sequential 16-token requests averaged 10.07 tokens/s at 1.597 s, while two concurrent requests averaged 3.408 s each. Peak inference-container usage was 175.4% CPU and 3.097/4 GiB memory. No GPU was used.

**Recorded metrics** (field names and units follow the source JSON):

| Metric field | Measured value |
|---|---:|
| `benchmark.sequential_mean_tokens_per_second` | 10.0677 |
| `benchmark.sequential_mean_latency_s` | 1.5973 |
| `benchmark.concurrent_mean_latency_s` | 3.4078 |
| `resource_monitoring.peak_inference_container_memory_gib` | 3.097 |
| `prometheus.successful_requests` | 6 |
| `prometheus.generated_tokens` | 144 |
| `prometheus.request_latency_observations` | 6 |
| `prometheus.request_latency_sum_s` | 17.7556 |

**Limitations:** Only three sequential and two concurrent 16-token benchmark requests; not a capacity test.; A separate 64-token probe was used for resource sampling.; Output quality was not evaluated and 16-token outputs are truncated.; TTFT and external process RAM peak were not measured.; Demo is a static replay of authentic service and monitoring results.; Containers were stopped after capture; the locally built image remains on the workstation.

### Result charts

![Dockerized Qwen Inference and Prometheus Monitoring: inference performance](docker-deployment-monitoring/media/charts/inference-performance.png)

<sub>inference performance</sub>

![Dockerized Qwen Inference and Prometheus Monitoring: inference performance panel](docker-deployment-monitoring/media/charts/inference-performance-panel.png)

<sub>inference performance panel</sub>

### Screenshots

![Actual health response and route list parsed from the live FastAPI OpenAPI document.](docker-deployment-monitoring/media/screenshots/02-fastapi-health-openapi.png)

<sub>Actual health response and route list parsed from the live FastAPI OpenAPI document.</sub>

![Live Prometheus query values for target health, successful requests, generated tokens and measured latency.](docker-deployment-monitoring/media/screenshots/04-prometheus-metrics.png)

<sub>Live Prometheus query values for target health, successful requests, generated tokens and measured latency.</sub>

### Demo video

[![Open Dockerized Qwen Inference and Prometheus Monitoring demo video](docker-deployment-monitoring/media/screenshots/02-fastapi-health-openapi.png)](docker-deployment-monitoring/media/demo.mp4)

[Open or download the MP4 demo](docker-deployment-monitoring/media/demo.mp4)

**Project files:** [README](docker-deployment-monitoring/README.md) · [Technical notes](docker-deployment-monitoring/technical-notes.md) · [Source code](docker-deployment-monitoring/src) · [Project metadata](docker-deployment-monitoring/project.json) · [Raw metrics](docker-deployment-monitoring/metrics.json).

---

Results are tied to the stated implementation mode and test scope. Simulation, public-dataset replay, pretrained inference, fine-tuning, and training from scratch are distinct claims; use the project documentation and source records to interpret each one.
