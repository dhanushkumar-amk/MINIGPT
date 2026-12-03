# Build order

Build MiniGPT in the order below. Each stage produces something the next stage needs. This is a guide for implementing and understanding the project from scratch; it is not a claim about the historical order of commits.

To run the existing project first, follow the [README quick start](../README.md#quick-start). For implementation, start with a small CPU configuration and move to larger experiments only after the correctness checks pass. Commands run from the repository root.

## Implementation sequence

| Order | Build | Main files to study or implement | Ready to continue when |
|---:|---|---|---|
| 1 | Environment and experiment configuration | [Development guide](development_guide.md), [debug config](../configs/debug.yaml), [requirements](../requirements-dev.txt) | Imports work, configuration loads, and a seed and fresh output directory are recorded. |
| 2 | Document loading, cleaning and data splits | [Loader](../data/load_documents.py), [splitter](../data/split_dataset.py), [source terms](../DATA_SOURCES.md) | Empty records and duplicates are removed; train, validation and test data are separated before tokenizer fitting. |
| 3 | Byte-level BPE tokenizer | [BPE](../tokenizer/bpe.py), [training](../tokenizer/train.py), [evaluation](../tokenizer/evaluate.py) | Text round-trips correctly, special tokens work, and vocabulary size is recorded. Fit only on training data. |
| 4 | Token streams and next-token batches | [Token preparation](../data/prepare_token_stream.py), [dataset](../data/dataset.py) | Inputs and targets have the intended shapes and targets are shifted by one token. Prepare each split separately. |
| 5 | Baseline decoder-only Transformer | [Configuration](../model/config.py), [embeddings](../model/embeddings.py), [attention](../model/attention.py), [Transformer](../model/transformer.py) | Forward loss is finite, attention is causal, and a tiny batch can be overfit. Start with learned positions, LayerNorm and GELU. |
| 6 | Training infrastructure | [Trainer](../training/trainer.py), [optimization](../training/optimization.py), [checkpoints](../training/checkpoint.py), [verification](../evaluation/training_infrastructure_report.md) | Warmup/cosine scheduling, accumulation, mixed precision, resume behavior, logging and early stopping pass their checks. |
| 7 | Baseline pretraining and validation | [Pretraining](../training/pretrain.py), [language-model evaluation](../evaluation/evaluate_lm.py), [thermal guard](../training/thermal.py) | A bounded run saves a reloadable checkpoint, validation loss/perplexity and run settings. Validate the thermal guard before a monitored GPU run. |
| 8 | Reference generation and decoding | [Generation](../inference/generation.py), [CLI](../inference/generate.py), [generation benchmark](../evaluation/benchmark_generation.py) | Uncached generation works; temperature, top-k, top-p and repetition settings can be compared on validation prompts. |
| 9 | Modern architecture variants | [Normalization](../model/normalization.py), [feed-forward](../model/feedforward.py), [attention](../model/attention.py), [architecture comparison](../evaluation/compare_architectures.py) | RoPE, RMSNorm, SwiGLU and GQA pass correctness checks. Compare baseline and modern variants with matched token budgets and recorded parameter counts. |
| 10 | Technical adaptation: full SFT and LoRA | [SFT data](../data/sft_dataset.py), [SFT](../training/sft.py), [LoRA](../training/lora.py), [methodology](training_methodology.md) | Both adaptation paths produce checkpoints and validation metrics on the same task. Keep final test prompts out of tuning. |
| 11 | Held-out technical evaluation and catalog retrieval | [Quality benchmark](../evaluation/benchmark_technical_quality.py), [retrieval tests](../evaluation/test_technical_retrieval.py), [v3 report](../evaluation/results/technical_v3/report.md) | Generation accuracy, repetition, refusals and retrieval diagnostics are reported separately. Tune decoding and retrieval thresholds on validation data, then evaluate the held-out test. |
| 12 | Inference cache, attention backends and precision | [KV cache](../model/cache.py), [runtime](../inference/runtime.py), [runtime tests](../evaluation/test_inference_runtime.py) | Cached and uncached outputs agree within appropriate numerical tolerances; prefill/decode, cache allocation, SDPA and supported precision/quantization paths are validated. |
| 13 | Scheduling and concurrent requests | [Scheduler](../inference/scheduler.py), [runtime report](../evaluation/inference_runtime_report.md) | Bounded queues, continuous batching, request isolation and cancellation release resources correctly under concurrent work. |
| 14 | API, security and observability | [Server](../api/server.py), [OpenAI subset](../api/openai_compat.py), [production controls](../api/production.py), [API tests](../evaluation/test_production_api.py) | Validation, authentication, rate limits, health/readiness, metrics and streaming cancellation pass integration tests. |
| 15 | Browser playground | [React app](../frontend/src/App.tsx), [client helpers](../frontend/src/lib.ts), [quick start](../README.md#quick-start) | The UI reaches the API, renders streaming output and distinguishes catalog answers from generated answers. |
| 16 | End-to-end benchmarks and profiling | [Benchmark suite](../evaluation/benchmark_suite.py), [HTTP load test](../evaluation/load_test.py), [runtime profiler](../evaluation/profile_runtime.py), [methodology](benchmark_methodology.md) | TTFT, TPOT, throughput, latency percentiles, memory and quality are saved with checkpoint, hardware, settings and sample counts. Measure queueing and real HTTP behavior explicitly. |
| 17 | Optional GPU optimization | [Triton kernels](../inference/triton_kernels.py), [kernel benchmark](../evaluation/benchmark_cuda_kernels.py), [CUDA guide](cuda_kernel_guide.md) | Kernel correctness passes before speed comparisons. Record regressions and measure end-to-end impact separately from kernel timings. |
| 18 | Packaging, CI and release documentation | [Dockerfile](../Dockerfile), [workflows](../.github/workflows), [model card](technical_v3_model_card.md), [chart renderer](../evaluation/render_benchmark_charts.py) | Tests and container checks pass; release artifacts have provenance, limitations and reproducible reports. Verify remote CI and publishing results separately. |

## Practical milestones

1. **Working language model: stages 1-8.** Deliver a tokenizer, trained baseline, validation report and working generation command.
2. **Measured technical research model: stages 9-11.** Deliver architecture and adaptation comparisons plus an untouched held-out evaluation. Improved loss alone does not establish useful answer generation.
3. **Concurrent demo service: stages 12-15.** Deliver a tested runtime, API and playground with explicit queue and cancellation behavior.
4. **Reproducible release: stages 16-18.** Deliver workload-specific benchmarks, optional measured optimizations, deployment checks and documented artifacts.

## Verify before moving on

Use the focused test groups for the subsystem you changed:

```powershell
# Training, resumption and thermal control
.\.venv\Scripts\python.exe -m pytest evaluation/test_training_infrastructure.py evaluation/test_thermal_training.py -q

# Architecture and inference behavior
.\.venv\Scripts\python.exe -m pytest evaluation/test_modern_architecture.py evaluation/test_inference_runtime.py -q

# Technical data, retrieval and concurrent API behavior
.\.venv\Scripts\python.exe -m pytest evaluation/test_technical_v3_data.py evaluation/test_technical_retrieval.py evaluation/test_production_api.py -q
```

CUDA-specific checks require supported hardware and optional dependencies. These commands test behavior; they do not train a model or prove benchmark performance. See the [development guide](development_guide.md) for data/tokenizer/training examples and the [checklist](../checklist.md) for project progress.

## Current result to preserve in reports

The published v3 checkpoint uses the medium **baseline** architecture. Its fresh technical test recorded **0/16 answerable exact matches**. The separate 91-fact catalog supplies the useful source-backed demo answers. Keep those results distinct when documenting what each stage achieved; the build order does not mark reliable generated technical QA as complete.
