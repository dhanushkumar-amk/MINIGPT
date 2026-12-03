# Benchmark visualization gallery

Ten Matplotlib figures summarize saved MiniGPT measurements. Each is available as
a README-ready PNG and a standalone SVG. The renderer does not train models,
simulate measurements, or run new benchmarks.

| Chart form | Used for |
|---|---|
| Bar charts | Backend throughput, serialized state size, memory and perplexity |
| Box plots with individual observations | Repeated-run latency distributions |
| Line charts | Training/validation curves, sampled temperatures and concurrency scaling |
| Annotated heatmaps | Generated-answer diagnostics and kernel timing ratios |

The source and output SHA256 hashes are in the
[figure manifest](assets/benchmark_charts.json). Figures using Phase 17 data describe
the earlier medium SFT checkpoint; they are not performance measurements of v3.

## 1. Inference throughput

![Inference throughput by device and backend](assets/inference_throughput.png)

[SVG](assets/inference_throughput.svg) · [Source](../evaluation/results/phase17/benchmark.json)

CPU and CUDA are separate panels. Fixed prompt, 24 output tokens, two warmups,
20 measured runs. Tokens/s divides total output tokens by total measured time.
CPU quantization was slower than CPU FP32 in this workload.

## 2. Repeated-run latency

![Latency box plots and all repeated measurements](assets/latency_distribution.png)

[SVG](assets/latency_distribution.svg) · [Source](../evaluation/results/phase17/benchmark.json)

Dots are the actual measured runs. Boxes cover P25-P75, whiskers extend to observed
values within P5/P95 bounds, and diamonds identify interpolated P95. These are
sample distributions, not confidence intervals. The panels use different y-axis
ranges, and 20 observations do not establish a dependable production tail latency.

## 3. Time to first token and time per output token

![TTFT and TPOT by backend](assets/token_latency.png)

[SVG](assets/token_latency.svg) · [Source](../evaluation/results/phase17/benchmark.json)

TTFT includes prefill and first-token generation. TPOT excludes the first token and
is averaged per run; the plot shows P50 across runs. Both are milliseconds, but
they represent different quantities and use separate x-axis ranges. Timing excludes
tokenization, queueing and transport and synchronizes CUDA after each token.

## 4. CPU quantization: state size and quality

![CPU weight formats, serialized size and answer-token perplexity](assets/quantization_size_quality.png)

[SVG](assets/quantization_size_quality.svg) · [Source](../evaluation/results/phase17/benchmark.json)

Serialized state excludes optimizer/runtime memory. Linear weights are quantized;
embeddings and tied output weights stay floating point. Perplexity scores the
earlier 61-example TechQA answer test, not the fresh v3 test, and does not measure
semantic correctness. Smaller state does not imply faster inference.

## 5. GPU inference allocation

![GPU inference peak memory](assets/gpu_memory.png)

[SVG](assets/gpu_memory.svg) · [Source](../evaluation/results/phase17/benchmark.json)

Values are the PyTorch allocator's peak live tensor memory during the measured
direct decoding workload. They are not GPU device-wide usage or whole-process
resident memory. Compare these CUDA variants within this workload.

## 6. Concurrent request scaling

![Request throughput and latency at one, two and four clients](assets/concurrency_scaling.png)

[SVG](assets/concurrency_scaling.svg) · [Source](../evaluation/results/phase17/benchmark.json)

The in-process ASGI experiment sends 12 requests at each concurrency level.
Throughput increases while queueing can increase per-request latency. The real
loopback HTTP test is a separate experiment and is not inserted into these curves.

## 7. Training behavior and sampled GPU temperature

![Training losses, full SFT versus LoRA, and sampled GPU temperature](assets/training_diagnostics.png)

[SVG](assets/training_diagnostics.svg) · [v3 metrics](../evaluation/results/technical_v3/training_run.json)
· [v2 comparison](../evaluation/results/technical_v2/training_runs.json)
· [Raw thermal samples](../evaluation/results/technical_v3/thermal_samples.csv)

The first panel shows v3's decreasing training loss and validation plateau; its
selected checkpoint is epoch two. The second panel compares full SFT and LoRA on
the shared v2 task. Losses from v2 and v3 are not directly comparable because data
and targets differ. The third panel connects sampled GPU readings, preserving the
unobserved gap between training and evaluation. CPU temperature was not measured.

## 8. Fresh held-out model quality

![Fresh held-out reference prediction and generated-answer diagnostics](assets/technical_quality.png)

[SVG](assets/technical_quality.svg) · [Source](../evaluation/results/technical_v3/benchmark.json)

Both models see the same 20 fresh prompts: 16 answerable and four unanswerable.
The heatmap uses a fixed 0-1 range and prints the scores. Better conditional
perplexity did not yield correct answer generation. Overall F1 gains reflect
refusal wording. Catalog lookup performance is a separate diagnostic.

## 9. Architecture ablations

![Short matched-budget architecture comparison](assets/architecture_comparison.png)

[SVG](assets/architecture_comparison.svg) · [Source](../evaluation/results/modern_architecture_comparison.json)

Seven variants use identical token streams, one seed and 16,384 training tokens.
Baseline/modern parameter counts are approximately matched, while some component
ablations change parameter count. This short experiment is not a converged ranking.

## 10. Fused CUDA kernel timing ratios

![Triton eager timing ratios across operations, dtypes and tensor shapes](assets/cuda_kernel_heatmap.png)

[SVG](assets/cuda_kernel_heatmap.svg) · [Source](../evaluation/results/cuda_kernels/benchmark.json)

Each cell is PyTorch eager time divided by Triton eager time: above one is faster
Triton execution; below one is slower. The diverging scale centers at one. Each
method used 20 samples of 100 repeated launches after warmup, excluding compilation.
These operation-level measurements include eager allocation/launch effects and
exclude GEMMs. They are not whole-model token-throughput improvements. Separate
CUDA Graph replay timings remain in the raw report.

## Regenerate

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-release.txt
.\.venv\Scripts\python.exe -m evaluation.render_benchmark_charts
```

The tracked JSON/CSV inputs are sufficient; no checkpoint, downloaded dataset,
GPU or fresh training run is required. Matplotlib/NumPy versions and file hashes
are captured in the manifest. See the [benchmark methodology](benchmark_methodology.md)
for experimental limits and [README](../README.md#measured-results) for the overview.
