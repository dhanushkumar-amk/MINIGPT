# MiniGPT resume bullets

**MiniGPT | Custom Language Model Training and Inference**

**Technologies:** Python, PyTorch, CUDA, Triton, FastAPI, React, TypeScript, Prometheus, Docker, GitHub Actions, Hugging Face.

## Recommended four bullets

Use these for an ML engineering or AI engineering resume. Retain the workload qualifiers when quoting benchmark numbers.

- Built a **13.9M-parameter decoder-only Transformer** in PyTorch with a custom **8,192-token BPE tokenizer**; continued pretraining through **31M Wikipedia targets** and implemented supervised fine-tuning and LoRA adaptation.
- Engineered **preallocated KV caches, continuous batching, bounded request queues and streaming cancellation**; measured **15.69 requests/s at four-client concurrency** on an RTX 3050 in an in-process API benchmark.
- Implemented native CPU **INT8 and packed INT4 inference**; reduced serialized model state by **57.3% with INT8**, from **53.02 to 22.66 MiB**, and evaluated quantization effects on latency and held-out answer-token perplexity.
- Delivered a **FastAPI and React playground** with streaming generation, OpenAI-compatible completion endpoints and Prometheus metrics; added Docker delivery through GitHub Actions and verified **68 Python tests and five frontend tests**.

## Four bullets by project area

- **Transformer:** Built a **13.9M-parameter language model from scratch in PyTorch** with an **8,192-token byte-level BPE tokenizer**, positional embeddings, multi-head causal self-attention, and Transformer decoder blocks; continued pretraining through **31M Wikipedia targets**.

- **Inference:** Engineered **KV caching, separate prefill/decode phases, continuous batching, bounded queues, and streaming cancellation**, measuring **15.69 requests/s at four-client concurrency**, versus **8.05 requests/s with one client**, in a local RTX 3050 in-process API benchmark.

- **Fine-tuning:** Implemented **supervised fine-tuning and rank-eight LoRA** with prompt-loss masking, reducing trainable parameters from **13.89M to 110,592 (99.2% fewer)** and comparing both methods on **61 held-out technical questions**.

- **Benchmarking:** Developed reproducible **TTFT, TPOT, latency percentile, throughput, memory, and quantization benchmarks**; measured **13.1% higher generation throughput with SDPA** on a fixed RTX 3050 workload and **57.3% smaller serialized model state with CPU INT8**, exporting JSON/CSV reports and Matplotlib charts.

Use this version instead of the recommended set when you want one bullet each for architecture, inference, fine-tuning and benchmarking. The evidence and claim boundaries below apply to both sets.

## Alternatives by role

Replace a recommended bullet with a relevant alternative; do not use every bullet on the same resume.

### Model training and evaluation

- Compared full fine-tuning with **rank-eight LoRA**, reducing trainable parameters by **99.2%**, from **13,891,584 to 110,592**, and evaluated both methods on **61 held-out technical questions** using shared data and evaluation settings.
- Continued Wikipedia pretraining with **10M additional targets from 1,237 new articles**, excluding 2,997 prior selected article titles; reduced fixed-stream validation perplexity by **13.6%**, from **18.79 to 16.24**.
- Verified exact checkpoint resumption for fixed-order training across **CPU FP32 and CUDA FP16/BF16**, including dropout RNG, AdamW, scheduler and scaler state; implemented early stopping and automatic experiment logging.

### Inference and GPU engineering

- Benchmarked PyTorch **SDPA against manual attention** over 20 generation runs; measured **13.1% higher output throughput**, from **214.5 to 242.5 tokens/s**, on a fixed RTX 3050 workload.
- Implemented **Triton RMSNorm, SwiGLU and residual-normalization fusion**; measured up to **5.88x faster execution** than PyTorch eager for one fixed FP16 fused-kernel microbenchmark and captured CUDA/NVTX traces with Nsight Systems.

### Backend and platform engineering

- Implemented Bearer authentication, rate limiting, structured errors, readiness probes and Prometheus instrumentation; completed **24/24 loopback HTTP requests at concurrency four**, measuring **11.46 requests/s** in the recorded local test.
- Published a **versioned research checkpoint on Hugging Face** with a model card, dataset provenance and a verified remote weight hash; maintained reproducible training, benchmark and release reports in GitHub.

## Evidence for interviews

| Claim | Measurement and scope | Source |
|---|---|---|
| Custom model and tokenizer | 13,891,584 parameters; vocabulary 8,192; six blocks; context 256 | [Model specification](model_specification.md) |
| 31M Wikipedia targets | Cumulative raw-text continuation; QA/replay targets counted separately | [31M continuation](../evaluation/results/wikitext_31m/report.md) |
| Concurrent API throughput | 8.05 requests/s at one client; 15.69 at four, a 94.9% increase when concurrency changes; same fixed in-process workload | [Phase 17 benchmark](../evaluation/results/phase17/report.md) |
| INT8 storage reduction | 53.02 to 22.66 MiB, 57.3% smaller serialized state; answer-token test perplexity 83.98 to 84.04; CPU latency regressed | [Quantization benchmark](../evaluation/results/phase17/report.md) |
| LoRA trainable parameters | 13,891,584 to 110,592, a 99.2% reduction; not a measured 99.2% memory or runtime reduction | [Full SFT versus LoRA](../evaluation/results/technical_quality/report.md) |
| Latest pretraining improvement | Validation perplexity 18.7931 to 16.2360, a 13.6% reduction on the same repeated stream | [31M measurements](../evaluation/results/wikitext_31m/summary.json) |
| SDPA throughput | 214.5 to 242.5 output tokens/s, a 13.1% increase on the measured workload | [Phase 17 benchmark](../evaluation/results/phase17/report.md) |
| Triton kernel speedup | Up to 5.88x for residual RMSNorm, shape [512, 1536], FP16, eager execution; includes launch/allocation effects; excludes end-to-end model execution | [Kernel benchmark](../evaluation/results/cuda_kernels/report.md) |
| HTTP load test | 24 requests; concurrency four; 11.46 requests/s; P95 734.20 ms; no warmup excluded | [Loopback load results](../evaluation/results/production/load_test.json) |
| Test counts | Full local suite: 68 Python tests, no failures/skips; five frontend tests and production build passed; CI runs a selected suite | [Checklist audit](../evaluation/results/checklist_audit/report.md) |
| Checkpoint resumption | Exact comparisons under fixed-order loaders; general shuffled/multiworker resumption is not implemented | [Training verification](../evaluation/training_infrastructure_report.md) |
| Hugging Face release | Earlier technical-v3 research checkpoint; successful upload and remote weight hash verification | [Publication receipt](../evaluation/results/technical_v3/huggingface_upload.json) |

## Claim boundaries

These bullets describe an engineering research project and specific local experiments. Do not describe the model as a reliable general technical assistant, the local benchmarks as production-scale traffic, or the kernel speedup as a 5.88x improvement in overall model throughput.

The current 31M + QA model scored **0/28 exact on repeated held-out public QA**; all 20 reviewed public/authored outputs were incorrect or irrelevant. Its **12/13 known-prompt matches are not general accuracy**. The 13.6% perplexity reduction measures text prediction, not factual answering. LoRA and quantization results do not establish preserved semantic accuracy or inference speedups.

The current QA weights remain local; the published Hugging Face artifact is the older technical-v3 checkpoint. Modern architecture options were compared in separate small experiments; they are not all enabled in the served baseline. The demonstration video remains deferred by the user.
