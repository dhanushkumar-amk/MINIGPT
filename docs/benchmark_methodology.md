# Benchmark methodology and evidence index

## Measurements

The [Phase 17 report](../evaluation/results/phase17/report.md) and its JSON/CSV
artifacts cover seven device/weight/backend configurations of the same medium SFT
checkpoint. Direct generation uses a fixed prompt, greedy decoding, 24 output
tokens, EOS disabled, two warmups and 20 measured repetitions. CUDA synchronizes
after every token. TTFT ends when the first token is available; TPOT is
`(total_latency - TTFT) / (output_tokens - 1)`. Aggregate throughput divides all
measured output tokens by all measured durations. Direct timing excludes tokenization,
queueing, transport and response serialization.

P50/P95/P99 are empirical NumPy percentiles; 20 samples make tail estimates coarse.
GPU peak is allocator memory during direct decoding, not process or device-wide
memory. Training throughput includes forward/backward/AdamW on a repeated real
training batch and excludes data loading. Its benchmark updates are discarded.
Model size is serialized state_dict bytes, excluding optimizer and runtime state.

CPU FP32, native INT8 and native packed INT4 are compared on CPU; CUDA FP32/manual,
uncached FP32, SDPA and FP16 are compared on the RTX 3050. CPU quantized timings
must not be presented as isolated speedups over a different CUDA device. Quantization
covers Linear weights; embeddings and tied output projection remain floating point.

## Quality

Full TechQA validation/test splits contain 60/61 examples. Conditional answer loss
masks prompt targets and scores only reference tokens that fit the context;
perplexity is the exponential of token-weighted loss. It differs from the separate
full-document perplexity in the continuation report. Greedy generation for Phase 17
uses a 32-token cap. Exact match is strict; overlap precision is lexical and repeated
trigrams can miss character loops. None is a substitute for expert semantic review.

The [technical quality comparison](../evaluation/results/technical_quality/report.md)
instead uses validation-selected sampling and a 48-token limit. Do not compare its
overlap/repetition values directly with Phase 17 as if settings were identical.
Retrieval threshold selection uses validation and a training-only question catalog.
Four synthetic negatives are only a diagnostic, not a calibrated confidence study.

## Architecture and API comparisons

The [architecture report](../evaluation/modern_architecture_report.md) compares
seven short, seed-42 runs with identical token streams, 16,384 training tokens and
32 optimizer updates each. Baseline/modern parameter budgets are approximate.
The modern model's 6.9408 versus baseline 7.0239 validation loss is a single-seed,
small-budget observation, not a converged quality ranking.

Phase 17 concurrency uses an in-process ASGI client, includes server queueing and
uses EOS stopping. The separate [production load run](../evaluation/results/production/load_test.json)
uses real loopback HTTP/Uvicorn: 24 requests, four clients, 24 requested tokens.
All requests succeeded. Its 11.46 requests/s differs from the in-process 15.69
requests/s because the experiments have different transport and runtime overhead.
The HTTP run overlapped local tests and is not an isolated capacity study.

## Reproduce and inspect

```powershell
python -m evaluation.benchmark_suite
python -m evaluation.benchmark_technical_quality
python -m evaluation.compare_architectures data/processed/tinystories/dataset tokenizer/tokenizer.json evaluation/results/modern_architecture_comparison.json --max-steps 64 --train-documents 256 --validation-documents 32
python -m evaluation.render_benchmark_charts
```

Local model/data artifacts and requirements are prerequisites. JSON reports retain
sample outputs, timing samples, configuration and data hashes where implemented.
Charts are generated from tracked reports without rerunning or changing the measured
results. Published resume claims should name their workload and device and retain
links to this evidence.

## Visualization artifacts

The [gallery](benchmark_visualizations.md) contains ten Matplotlib figures with
PNG and SVG exports: throughput, latency samples, TTFT/TPOT, state size/quality,
GPU memory, concurrency, training/temperature traces, fresh model-quality scores,
architecture ablations and custom-kernel timing ratios. The
[manifest](assets/benchmark_charts.json) records input/output hashes and plotting
library versions. V3 raw temperature readings are tracked alongside their summary
so the plots can be regenerated without local training logs. No confidence intervals,
synthetic timings or new benchmark measurements are introduced by rendering.
