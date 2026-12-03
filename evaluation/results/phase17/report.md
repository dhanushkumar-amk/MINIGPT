# Phase 17 benchmark

Direct timing excludes tokenization/queue/transport, synchronizes CUDA after each token, greedy fixed length with EOS disabled. TPOT excludes first token. API load test uses EOS stopping and ASGI TestClient, including queueing but excluding real network. Quality is answer-token loss/perplexity and lexical proxies; exact-match accuracy is strict, not semantic grading. Quantized CPU kernels cannot be compared to CUDA precision modes as isolated precision speedups. P99 from 20 runs is a coarse empirical estimate.

Hardware: NVIDIA GeForce RTX 3050; CPU: AMD64 Family 25 Model 33 Stepping 0, AuthenticAMD; PyTorch 2.11.0+cu128. Seed 42; four CPU threads.

## Direct inference

| Variant | TTFT P50 ms | TPOT P50 ms | Latency P50/P95/P99 ms | Tokens/s | State MiB | Peak GPU MiB |
|---|---:|---:|---|---:|---:|---:|
| cpu_fp32 | 7.17 | 4.36 | 107.24/112.23/113.27 | 222.2 | 53.02 | n/a |
| cpu_int8 | 7.57 | 5.04 | 123.27/137.93/138.02 | 190.8 | 22.66 | n/a |
| cpu_int4 | 114.53 | 7.87 | 297.60/315.69/317.88 | 80.7 | 20.12 | n/a |
| cuda_fp32_cached | 4.93 | 4.65 | 111.79/112.55/112.89 | 214.5 | 53.02 | 67.78 |
| cuda_fp32_uncached | 4.43 | 4.51 | 108.18/110.61/116.69 | 221.3 | 53.02 | 67.06 |
| cuda_fp32_sdpa | 4.07 | 4.12 | 98.79/100.80/100.89 | 242.5 | 53.02 | 68.72 |
| cuda_fp16 | 4.89 | 4.40 | 106.24/109.99/112.28 | 224.9 | 26.53 | 39.77 |

## Full TechQA quality splits

Answer-token loss masks the prompt, scores only the reference answer portion that fits the context, and appends EOS when it fits. This is conditional answer perplexity, not full-document perplexity. Generation uses greedy decoding, EOS stopping and a 32-token limit. Exact match is the reported technical answer accuracy measure; it is strict and does not replace semantic review. Repetition uses word trigrams and can miss character loops.

| Variant | Split | Loss | Perplexity | Exact match | Answer overlap | Repeated trigrams |
|---|---|---:|---:|---:|---:|---:|
| cpu_fp32 | validation | 4.2849 | 72.60 | 0.0000 | 0.1770 | 0.2481 |
| cpu_fp32 | test | 4.4306 | 83.98 | 0.0000 | 0.1405 | 0.2610 |
| cpu_int8 | validation | 4.2864 | 72.71 | 0.0000 | 0.1731 | 0.2640 |
| cpu_int8 | test | 4.4313 | 84.04 | 0.0000 | 0.1389 | 0.2809 |
| cpu_int4 | validation | 4.2871 | 72.76 | 0.0000 | 0.1891 | 0.2689 |
| cpu_int4 | test | 4.4291 | 83.85 | 0.0000 | 0.1497 | 0.2686 |
| cuda_fp16 | validation | 4.2849 | 72.60 | 0.0000 | 0.1770 | 0.2481 |
| cuda_fp16 | test | 4.4306 | 83.98 | 0.0000 | 0.1406 | 0.2546 |

## Training

21826.4 tokens/s over 5120 tokens and 10 updates on cuda. Fixed real training batch, includes forward/backward/AdamW; excludes data loading; discarded weight updates.

## Concurrent API requests

| Clients | Requests/s | Output tokens/s | Request P50/P95/P99 ms |
|---:|---:|---:|---|
| 1 | 8.05 | 193.1 | 124.42/125.01/125.41 |
| 2 | 8.19 | 196.6 | 243.57/245.38/246.66 |
| 4 | 15.69 | 376.6 | 252.54/260.28/260.44 |

## Scope and reproduction

CPU INT8/INT4 use native packed kernels. Embeddings and tied output weights remain floating point. State size is serialized state_dict size, excluding optimizer, interpreter and runtime workspace. GPU peak includes live tensors during direct decoding; CPU peak allocator memory is not measured. The fixed inference prompt and short outputs are a microbenchmark, not representative production traffic. P99 has high uncertainty with only 20 runs. Concurrent tests are in-process ASGI tests, not network load tests. No inference precision or quantization format is selected using the test split.

Install requirements-dev.txt and run:

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark_suite
```

Requires the local full-SFT checkpoint, tokenizer, and TechQA splits. benchmark.json records checkpoint/tokenizer/data hashes, model config, hardware, every timing sample, per-example quality outputs and concurrent-request samples. inference.csv contains the direct inference summary.
