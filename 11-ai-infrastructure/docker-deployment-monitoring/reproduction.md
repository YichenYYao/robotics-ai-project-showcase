# Reproduction

## Prerequisites

- Docker Engine and Docker Compose.
- Public `Qwen/Qwen2.5-0.5B-Instruct` snapshot revision `7ae557604adf67be50417f59c2c2f167def9a775` in the local Hugging Face cache.
- About 4 GiB RAM available to the inference container, plus Docker image storage.

## Start the services

```bash
export QWEN_MODEL_CACHE="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct"
docker compose config -q
docker compose up -d --build
docker compose ps
curl http://127.0.0.1:18080/healthz
```

OpenAPI documentation is at `http://127.0.0.1:18080/docs`; Prometheus is at `http://127.0.0.1:19090`. Both are bound to localhost.

## Inference and benchmark

```bash
python3 src/benchmark.py
curl -H 'Content-Type: application/json' \
  -d '{"prompt":"Summarize this engineering result.","max_new_tokens":16}' \
  http://127.0.0.1:18080/generate
curl http://127.0.0.1:18080/metrics
```

Prometheus scrapes at two-second intervals. The supplied benchmark sends three sequential warm-service requests, then two concurrent requests. It writes individual raw responses and summary statistics to `results/benchmark.json`.

## Stop only this project’s services

```bash
docker compose down
```

The captured portfolio run used the parameters in `configs/deployment.json`. It did not include model weights in the image and did not grant the container GPU access.
