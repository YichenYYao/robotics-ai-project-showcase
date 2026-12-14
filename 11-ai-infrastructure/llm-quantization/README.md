# Qwen FP32 vs Dynamic INT8 on CPU

Qwen serialized state shrank from 1,884.69 to 861.06 MiB. Fixed-length throughput rose from 11.60 to 21.15 generated tokens/s. Both modes matched 3/4 expected keywords.

## Method

The same Qwen model is warmed up, then tested on four prompts with exactly 16 generated tokens per prompt. The INT8 run converts 168 attention and MLP linear layers with the PyTorch x86 dynamic quantization backend. The benchmark times the generation call and independently measures the prefill forward pass. The video is a slideshow of the benchmark outputs.

## Limitations

Serialized state size does not measure process RAM. Standalone prefill does not measure end-to-end time to first token. Four keyword checks are a narrow output test.

## Artifacts

- [Demo](media/demo.mp4)
- [Metrics](metrics.json)
- [Raw result](results/benchmark.json)
- [Reproduction](reproduction.md)
- [Technical notes in Chinese](technical-notes.md)
- [Sources](sources.md)

## Screenshot captions

- [01-serialized-state-mib](media/screenshots/01-serialized-state-mib.png) · Serialized state size is compared in MiB.
- [02-tokens-per-second](media/screenshots/02-tokens-per-second.png) · Throughput uses exactly 16 generated tokens per prompt.
- [03-mean-latency-s](media/screenshots/03-mean-latency-s.png) · Mean generation wall time includes the complete generation call.
- [04-mean-prefill-s](media/screenshots/04-mean-prefill-s.png) · The prefill forward pass is timed independently.
- [05-expected-word-hits](media/screenshots/05-expected-word-hits.png) · Both modes match three out of four expected keywords.

## Separate process-memory and first-token run

An independent CPU experiment used separate processes for FP32 and Dynamic INT8. After warmup, sampled peak inference RSS was 2,707.59 MiB and 3,181.64 MiB respectively. Mean local first-token time was 135.31 ms and 78.56 ms respectively. This times the local client from text templating and tokenization through the first emitted generation token. It has no network serving or queue component. RSS is process-resident memory, includes runtime and allocator-owned pages, and was sampled every 20 ms during the measurement window. These results remain separate from the original serialization and prefill comparisons.

- [FP32 raw run](runs/cpu-rss-first-token/results/fp32.json)
- [INT8 raw run](runs/cpu-rss-first-token/results/int8.json)
- [RSS chart](media/charts/peak-sampled-inference-rss-mib.png)
- [First-token chart](media/charts/mean-local-first-token-s.png)
