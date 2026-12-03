# Resume bullets backed by measured evidence

Choose the bullets that fit the role. Figures below describe local experiments,
not production traffic or generalized accuracy improvements.

- Built a 13.9M-parameter decoder-only Transformer in PyTorch with a custom
  8,192-token BPE tokenizer, full/LoRA fine-tuning, and configurable RoPE,
  RMSNorm, SwiGLU, GQA and SDPA components.
- Implemented a bounded continuous inference scheduler, streaming cancellation,
  and preallocated KV caches; increased in-process ASGI request throughput from
  8.05 to 15.69 requests/s with four clients on a fixed RTX 3050 workload
  ([evidence](../evaluation/results/phase17/report.md)).
- Benchmarked manual attention against SDPA across 20 fixed-length generation
  runs on an RTX 3050; measured 242.5 versus 214.5 output tokens/s, a 13.1% increase
  for SDPA on that workload ([evidence](../evaluation/results/phase17/report.md)).
- Added native CPU INT8 and packed INT4 inference paths; reduced serialized model
  state from 53.02 to 22.66 MiB with INT8, a 57.3% reduction, while test answer-token
  perplexity changed from 83.98 to 84.04; documented the CPU latency regression
  ([evidence](../evaluation/results/phase17/report.md)).
- Compared full fine-tuning of 13,891,584 parameters against rank-eight LoRA with
  110,592 trainable parameters under shared data/settings, and evaluated generated
  answers on 61 held-out technical questions
  ([evidence](../evaluation/results/technical_quality/report.md)).
- Implemented text completion/chat compatibility endpoints, Bearer authentication,
  bounded rate limiting, Prometheus instrumentation and container CI; completed
  24/24 loopback HTTP requests at four-client concurrency, measuring 11.46 requests/s
  ([evidence](../evaluation/production_readiness_report.md)).
- Verified exact training resumption with dropout, optimizer, scheduler and scaler
  restoration across CPU FP32 and CUDA FP16/BF16; added early stopping and
  automated CPU/CUDA profiling
  ([evidence](../evaluation/training_infrastructure_report.md)).

Avoid claiming production-scale throughput, calibrated retrieval confidence,
general technical-answer accuracy improvements, or quantization speedups. Exact
technical answer match was zero on the reported test set. The small architecture
comparison used one seed and a short training budget. Hugging Face publication is
not complete until a successful upload receipt exists. The project demonstration
video is deferred at the user's request.
