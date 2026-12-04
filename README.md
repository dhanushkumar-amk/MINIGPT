# MiniGPT

**A small GPT built from scratch in PyTorch, with reproducible training, a source-backed technical demo, and measured inference experiments.**

**Model specification:** [Complete dimensions, weights, Transformer block, algorithms and training settings](docs/model_specification.md)

| Parameters | Blocks | Hidden width | Attention | MLP / activation | Dropout | Vocabulary / context |
|---:|---:|---:|---|---|---|---|
| 13,891,584 | 6 | 384 | 6 heads x 64; 6 KV heads | 384 → 1,536 → 384; GELU | 0.1 in training | 8,192 / 256 tokens |

The published baseline uses pre-LayerNorm, learned positional embeddings and tied input/output weights, released as FP32 safetensors. See the specification for exact weight shapes and parameter counts by component.

[Research checkpoint](https://huggingface.co/Dhanushkumaramk/minigpt-techqa/tree/main/technical-v3) · [Model card](docs/technical_v3_model_card.md) · [Architecture](docs/architecture.md) · [Benchmarks](docs/benchmark_methodology.md) · [Checklist](checklist.md)

MiniGPT covers data preparation, a custom byte-level BPE tokenizer, decoder-only Transformer training, full fine-tuning and LoRA, evaluation, and serving through FastAPI and a React playground. The main model has **13.9 million parameters**, an **8,192-token vocabulary**, and a **256-token context**.

> **Research status:** generated answers remain unreliable. The current local QA model recovered **12/13 known prompts**, but scored **0/28 exact matches on held-out public questions**, and all **20 reviewed held-out outputs were incorrect or irrelevant**. These are repeated small diagnostics. The separately published v3 model scored 0/16 on its fresh answerable test. The optional **91-fact catalog** is a separate lookup system, not model accuracy.

**Latest local training:** **31M Wikipedia-derived targets**, followed by four QA epochs on **7,381 complete short examples** with Wikipedia replay. See the [local model card](docs/qa_recovery_model_card.md), [methodology](docs/qa_recovery.md) and [measured QA results](evaluation/results/qa_recovery_31m/report.md). These weights are local; the linked Hugging Face release is the earlier v3 checkpoint.

**Current local playground:** the validation-selected **31M + QA checkpoint** runs on port **8003**, with the frontend at **http://127.0.0.1:5173**. Auto mode uses its trained chat template. See [startup commands](docs/local_qa_playground.md), the [frozen selection](evaluation/results/qa_serving/selection.json) and [live HTTP verification](evaluation/results/qa_serving/local_verification.json). Model generation is the default; catalog lookup is opt-in.

## Contents

**Project checklist:** [156/158 items complete](checklist.md), with reliable generated answers still unfinished and the demo video deferred. [Evidence audit and 68-test verification](evaluation/results/checklist_audit/report.md). This is an engineering completion count, not model accuracy.

- [Features](#features)
- [Build order](#build-order)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Technical demo](#technical-demo)
- [API](#api)
- [Model configurations](#model-configurations)
- [Training and evaluation](#training-and-evaluation)
- [Measured results](#measured-results)
- [Tests and deployment](#tests-and-deployment)
- [Project structure](#project-structure)
- [Documentation](#documentation)
- [Limitations and licensing](#limitations-and-licensing)

## Features

| Area | Implemented capabilities |
|---|---|
| Data | Normalization, deduplication, source manifests and reproducible splits |
| Architecture | Configurable RoPE, RMSNorm, SwiGLU, GQA and SDPA |
| Training | AdamW, warmup/cosine scheduling, accumulation, mixed precision, checkpoints, early stopping, full SFT and LoRA |
| Runtime | Prefill/decode, preallocated KV caches, bounded queues, continuous batching, streaming and cancellation |
| Precision | FP32/FP16/BF16 configuration; native CPU INT8 and packed INT4 experiments |
| API | Native generation/chat routes, a text-only OpenAI-compatible subset, authentication, rate limits and health probes |
| Playground | React/TypeScript UI, tokenizer inspection, benchmark views and attributed catalog answers |
| Observability | Prometheus-format metrics, profiling runners and JSON/CSV benchmark reports |
| Delivery | Docker and GitHub Actions test/build/container delivery workflow |

Optional inference-only Triton kernels implement RMSNorm, SwiGLU activation and residual-normalization fusion. Their [microbenchmarks](evaluation/results/cuda_kernels/report.md) report both improvements and regressions.

## Build order

Follow the **[step-by-step build order](docs/build_order.md)** to implement the project from scratch: data preparation, tokenizer, baseline model, training, technical adaptation, inference runtime, API, playground, benchmarks and release. The guide lists the relevant files and the checks to pass at each stage.

## Architecture

```mermaid
flowchart LR
    D[Documents and datasets] --> P[Preparation and held-out splits]
    P --> T[Custom BPE tokenizer]
    T --> M[GPT pretraining]
    M --> F[Full SFT or LoRA]
    F --> E[Evaluation and reports]
    F --> W[Research checkpoints]
    W --> A[FastAPI inference scheduler]
    C[Attributed technical catalog] --> A
    A --> U[React playground and HTTP clients]
```

The [detailed diagrams](docs/architecture.md) explain decoder blocks, cache ownership, request backpressure and deployment flow.

## Quick start

Use **Python 3.11**, Git, **Node.js 22.12+**, and npm. Commands use **PowerShell** from the repository root. CPU execution is sufficient for the demo.

### 1. Install

```powershell
git clone https://github.com/dhanushkumar-amk/MINIGPT.git
cd MINIGPT
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-release.txt
```

The release requirements include core dependencies plus Hub downloads, safetensors and chart tools. Other dependency sets:

| File | Purpose |
|---|---|
| [requirements.txt](requirements.txt) | Core model, training and API |
| [requirements-dev.txt](requirements-dev.txt) | HTTP/integration testing |
| [requirements-gpu.txt](requirements-gpu.txt) | Tested Windows PyTorch 2.11 / CUDA 12.8 setup |
| [requirements-kernels.txt](requirements-kernels.txt) | Optional platform-specific Triton installation |

### 2. Download the research checkpoint

This step works without existing local training artifacts. It downloads a pinned Hub release and wraps its safetensors into the `.pt` inference format expected by the API. No optimizer state or training data is needed.

```powershell
@'
import json
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

root = snapshot_download(
    repo_id="Dhanushkumaramk/minigpt-techqa",
    revision="9cf99daacec9facfcc516d4af0424366fe1a5d06",
    allow_patterns="technical-v3/*",
    local_dir="experiments/hub",
)
folder = Path(root) / "technical-v3"
torch.save(
    {
        "model_state_dict": load_file(str(folder / "model.safetensors")),
        "model_config": json.loads((folder / "config.json").read_text(encoding="utf-8")),
    },
    folder / "minigpt-medium.pt",
)
print(folder / "minigpt-medium.pt")
'@ | .\.venv\Scripts\python.exe -
```

The release uses custom MiniGPT loaders, **not Transformers AutoModel**. See the [model card](docs/technical_v3_model_card.md) for direct safetensors loading and limitations.

### 3. Start the API on CPU

```powershell
$env:MINIGPT_CHECKPOINT = "experiments/hub/technical-v3/minigpt-medium.pt"
$env:MINIGPT_TOKENIZER = "experiments/hub/technical-v3/tokenizer.json"
$env:MINIGPT_MODEL_CONFIG = "experiments/hub/technical-v3/model.yaml"
$env:OMP_NUM_THREADS = "4"

.\.venv\Scripts\python.exe -c "import uvicorn; from api.server import create_app; uvicorn.run(create_app(device_name='cpu'), host='127.0.0.1', port=8000)"
```

Readiness: `http://127.0.0.1:8000/health/ready` · API documentation: `http://127.0.0.1:8000/docs`.

For automatic CPU/CUDA selection, run `python -m uvicorn api.server:app --host 127.0.0.1 --port 8000` after setting the same artifact paths. Precision and quantization options are described in the [runtime report](evaluation/inference_runtime_report.md).

### 4. Start the playground

In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open Vite's printed address, normally `http://127.0.0.1:5173`. It proxies `/api` to backend port 8000. Build production assets with `npm run build`.

The local playground assumes API-key authentication is disabled. If `MINIGPT_API_KEYS` is configured, use a client or trusted proxy that sends the Bearer header; the playground currently has no API-key input.

## Technical demo

Enable **Use source-backed technical catalog** for lookup mode and try:

- `How do I parse a JSON string in Python?`
- `Which SQL clause filters rows?`
- `How do I read an environment variable?`

The catalog returns an authored answer and its official documentation link. Weak matches receive an explicit catalog miss. Uncheck the option to inspect the model's own generation.

```powershell
$body = @{
    prompt = "How do I parse a JSON string in Python?"
    max_new_tokens = 32
    use_technical_retrieval = $true
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
    -Uri "http://127.0.0.1:8000/generate" `
    -ContentType "application/json" `
    -Body $body
```

The **91/91 canonical lookup** result and eight unsupported-query diagnostics describe this finite catalog, not unseen-question accuracy or calibrated confidence. `MINIGPT_TECHNICAL_CATALOG` overrides the default [catalog file](data/technical_catalog.json).

## API

| Route | Purpose |
|---|---|
| `POST /generate` | Native generation or catalog lookup |
| `POST /chat` | Native chat generation or lookup |
| `POST /generate/stream` | Server-Sent Events with cancellation |
| `POST /tokenize` | Token IDs, decoded pieces and counts |
| `GET /model` | Configuration and retrieval availability |
| `GET /v1/models` | Compatible model listing |
| `POST /v1/completions` | Text completion protocol subset |
| `POST /v1/chat/completions` | Text chat completion protocol subset |
| `GET /health/live` | Liveness probe |
| `GET /health/ready` | Model/scheduler readiness probe |
| `GET /metrics` | Prometheus-format metrics |

The `/v1` subset supports text inputs, one choice, usage counts, finish reasons and streaming. Unsupported fields, including tools and multimodal inputs, are rejected. Catalog mode uses the native routes.

Set `MINIGPT_API_KEYS` to comma-separated Bearer keys to protect non-health routes. `MINIGPT_REQUESTS_PER_MINUTE` defaults to 60 per key, or direct client IP without authentication. Rate limits and inference queues are per process. The metrics endpoint does not deploy Prometheus or Grafana servers.

See [production API details](evaluation/production_readiness_report.md) for supported fields, request bounds and error behavior.

## Model configurations

| Configuration | Layers | Width | Query/KV heads | Context | Parameters |
|---|---:|---:|---:|---:|---:|
| [Debug](configs/debug.yaml) | 2 | 128 | 4 / 4 | 128 | ~1.46M |
| [Small](configs/small.yaml) | 4 | 256 | 4 / 4 | 256 | ~5.3M |
| [Medium](configs/medium.yaml) | 6 | 384 | 6 / 6 | 256 | ~13.89M |
| [Large](configs/large.yaml) | 8 | 512 | 8 / 8 | 512 | ~29.7M |
| [Modern debug](configs/experimental.yaml) | 2 | 128 | 4 / 2 | 128 | ~1.44M |
| [125M pilot](configs/125m.yaml) | 12 | 896 | 14 / 14 | 256 | 124.69M |

The baseline uses learned positions, LayerNorm, GELU MLPs and tied embeddings. YAML options enable RoPE, RMSNorm, SwiGLU, GQA and SDPA. Published v3 weights use the **medium baseline**, not the modern debug architecture. Changes to tensor shapes require matching checkpoints.

## Training and evaluation

Downloaded datasets and checkpoints are ignored by Git. Experiment commands require their referenced local artifacts; choose a fresh output directory for a new run.

| Workflow | Guide or command |
|---|---|
| Data and adaptation history | [Training methodology](docs/training_methodology.md) |
| Data/tokenizer/model examples | [Development guide](docs/development_guide.md) |
| Configured experiments | `python -m training.run_experiments configs/training_experiments.yaml` |
| Technical continuation/full SFT/LoRA | [Goal and reproduction](docs/technical_training_goal.md) |
| Answer-focused v3 training | [Protocol and commands](evaluation/results/technical_v3/report.md) |
| One-million-token Wikipedia pilot | [Methodology and commands](docs/wikipedia_pilot.md) · [Measured results](evaluation/results/wikitext_1m/report.md) |
| Five-million-token Wikipedia continuation | [Data selection and commands](docs/wikipedia_5m.md) · [Measured results](evaluation/results/wikitext_5m/report.md) |
| Next 5M tokens: 11M cumulative Wikipedia targets | [All-stage exclusions and commands](docs/wikipedia_11m.md) · [Measured results](evaluation/results/wikitext_11m/report.md) |
| Next 10M tokens: 21M cumulative Wikipedia targets | [Data and reproduction](docs/wikipedia_21m.md) · [Measured results](evaluation/results/wikitext_21m/report.md) |
| Next 10M tokens: 31M cumulative Wikipedia targets | [Data and reproduction](docs/wikipedia_31m.md) · [Measured results](evaluation/results/wikitext_31m/report.md) |
| Why answers did not improve | [Training diagnosis and evidence](evaluation/results/training_diagnosis/report.md) |
| QA recovery with Wikipedia replay | [Data and frozen selection method](docs/qa_recovery.md) · [Two-candidate pilot results](evaluation/results/qa_recovery/report.md) |
| QA adaptation on the 31M foundation | [Measured results and actual answers](evaluation/results/qa_recovery_31m/report.md) · [Local playground](docs/local_qa_playground.md) |
| New 125M architecture: staged training pilot | [Configuration and reproduction](docs/scaling_125m.md) · [Memory, learning and pilot measurements](evaluation/results/minigpt_125m/report.md) |
| Main benchmark | `python -m evaluation.benchmark_suite` |
| SFT/LoRA quality comparison | `python -m evaluation.benchmark_technical_quality` |
| Training/inference profiling | `python -m evaluation.profile_runtime` |
| Optional CUDA kernels/graphs | [CUDA guide](docs/cuda_kernel_guide.md) |

Exact checkpoint resumption is verified for fixed-order loaders; shuffled/distributed sampler resumption is not implemented. Early stopping saves the best qualifying snapshot separately from the final checkpoint.

The separate **124,693,504-parameter pilot** passed real GPU update/memory checks, a one-window memorization check and **262,144 targets of pretraining from random initialization**. Validation loss fell from **9.55 to 4.02**, with **2.24 GiB peak allocated GPU tensors** during the pilot. The new branch has this short training history, has not received QA adaptation and is not selected for the playground. [Measured results and limits](evaluation/results/minigpt_125m/report.md).

The separate **1,000,000-token Wikipedia pilot** completed in 138 seconds. Wikipedia validation perplexity fell from 1,391 to 51.55, but known QA exact matches fell from 13/13 to 0/13. Its candidate is saved separately and was not deployed; raw-text learning and conversational answering require separate evaluation. See the [full pilot report](evaluation/results/wikitext_1m/report.md).

The [next 5,000,000-token stage](evaluation/results/wikitext_5m/report.md) used 743 additional articles, bringing this chain to **6,000,000 Wikipedia targets**. It completed in 11 minutes 35 seconds and reduced validation perplexity from 51.55 to 29.86. QA remained 0/13 exact, so the playground retains its separate QA checkpoint; further raw-text training has not restored instruction-following.

The [following 5M-token stage](evaluation/results/wikitext_11m/report.md) adds 713 new articles while excluding all 1,008 earlier training articles, bringing the chain to **11M Wikipedia targets**. It completed in 11 minutes 41 seconds and reduced validation perplexity from 29.86 to 24.16. QA remained 0/13 exact. The candidate was not automatically deployed; it was later explicitly selected for local playground inspection, with the earlier QA backend preserved separately.

The [next 10M-token stage](evaluation/results/wikitext_21m/report.md) adds 1,276 new articles while excluding all 1,721 earlier training articles, bringing the chain to **21M Wikipedia targets**. It completed in 23 minutes 9 seconds and reduced validation perplexity from 24.16 to 18.79. QA remained 0/13 exact, so this training run preserved the playground's explicitly selected 11M checkpoint.

The [QA-recovery pilot](evaluation/results/qa_recovery/report.md) compares two four-epoch full-SFT runs on 7,381 complete short examples, with Wikipedia replay. Validation selected replay after every four QA batches. It recovered **12/13 known prompts**, but public direct QA remained **0/28 exact**, and all **20 reviewed held-out outputs were incorrect or irrelevant**. Wikipedia perplexity stayed at **19.79** versus 18.79 before QA. These results show learned-prompt recovery and limited forgetting, not reliable general answering.

The [additional 10M-token continuation](evaluation/results/wikitext_31m/report.md) brings the raw Wikipedia lineage to **31M targets**, selecting 1,237 new articles and excluding all 2,997 earlier titles. Validation perplexity improved from **18.79 to 16.24**, and test perplexity from **19.64 to 17.18**. Known QA remained **0/13**. The measured 69-minute-58-second training duration includes an application-requested Windows sleep; the [interruption record](evaluation/results/wikitext_31m/environment_events.json) and report preserve that delay and the temperature-sampling gap.

The [final QA adaptation](evaluation/results/qa_recovery_31m/report.md) adds **956,612 answer targets and 472,064 replay targets** across four epochs; these repeated presentations are separate from the 31M raw-text quota. QA validation loss improved from **4.22 to 2.55**, while Wikipedia perplexity moved from **16.24 to 17.85**. The final branch won the predeclared validation-only serving comparison. It recovered **12/13 known prompts**, but held-out public QA remained **0/28 exact**, with **20/20 reviewed outputs incorrect or irrelevant**. It is served locally as an experimental checkpoint, not a reliable general assistant. Final QA/evaluation GPU samples ranged **53–57°C**.

Recent technical runs used four CPU threads, small batches, a memory cap and 100-ms pacing. The thermal guard pauses at 62°C, resumes at 52°C and stops at 72°C or telemetry failure. The v3 run sampled **41–47°C GPU temperature**. Sampling can miss peaks; CPU temperature is not measured.

## Measured results

All figures below are generated with **Matplotlib from saved measurements**. They include real samples, units and workload captions. [Full visual gallery](docs/benchmark_visualizations.md) | [Source/figure hashes](docs/assets/benchmark_charts.json) | [Benchmark methodology](docs/benchmark_methodology.md).

### Wikipedia training progress

![Wikipedia perplexity and elapsed-time training throughput](evaluation/results/training_progress/wikipedia_progress.png)

Same model dimensions and fixed evaluation streams across five raw-text stages. Throughput includes pacing, checkpoint saves and interruptions; the 31M stage includes the recorded Windows sleep. These language-model scores do not measure factual answering. [Plot inputs and hashes](evaluation/results/training_progress/measurements.json).

### Latest QA adaptation

![QA validation loss and Wikipedia retention on the 31M foundation](evaluation/results/qa_recovery_31m/training_comparison.png)

![Known-prompt and held-out lexical overlap](evaluation/results/qa_recovery_31m/answer_comparison.png)

Lexical overlap is not semantic accuracy. The [full report](evaluation/results/qa_recovery_31m/report.md) includes generated answers, the failed semantic checks, training counts and frozen protocols.

### Inference throughput

These performance measurements use the **earlier medium full-SFT checkpoint** from Phase 17, not v3. Direct inference used a fixed prompt, 24 output tokens, two warmups and 20 measured runs. CPU and CUDA are shown separately.

| Measurement | Result | Evidence |
|---|---|---|
| RTX 3050, cached FP32/manual attention | 214.5 output tokens/s | [Phase 17](evaluation/results/phase17/report.md) |
| RTX 3050, FP32/SDPA | 242.5 output tokens/s | [Phase 17](evaluation/results/phase17/report.md) |
| CPU state size, FP32 to INT8 | 53.02 to 22.66 MiB | [Size and quality](evaluation/results/phase17/report.md) |
| CUDA FP32 training, fixed real batch | 21,826.4 target tokens/s | [Ten measured updates](evaluation/results/phase17/report.md) |
| In-process API, 1 to 4 clients | 8.05 to 15.69 requests/s | [ASGI benchmark](evaluation/results/phase17/report.md) |
| Loopback HTTP, 4 clients | 11.46 requests/s; 24/24 succeeded | [Load run](evaluation/results/production/load_test.json) |

![Measured inference throughput, separated into CPU and CUDA panels](docs/assets/inference_throughput.png)

[Vector export](docs/assets/inference_throughput.svg). CPU quantization was slower than CPU FP32 on this workload. Short cached generation was also slightly slower than uncached generation. Training throughput excludes data loading; thermally paced adaptation runs use different workloads and cannot be compared directly.

### Training dynamics and GPU temperature

![Training and validation curves, full SFT versus LoRA, and sampled GPU temperature](docs/assets/training_diagnostics.png)

[Vector export](docs/assets/training_diagnostics.svg) | [v3 training metrics](evaluation/results/technical_v3/training_run.json) | [Temperature samples](evaluation/results/technical_v3/thermal_samples.csv) | [v2 comparison](evaluation/results/technical_v2/training_runs.json).

The v3 validation curve stops improving while training loss keeps falling; the selected checkpoint is epoch two. The middle panel compares v2 full SFT and LoRA on their shared dataset. Do not compare losses across those different experiments as an architecture ranking. Temperature lines connect sampled readings; the gap between training and evaluation is unmeasured, and CPU temperature is not recorded.

### Fresh v3 quality evaluation

| Same fresh 20-example task | v2 baseline | v3 checkpoint |
|---|---:|---:|
| Conditional answer perplexity | 245.15 | 59.68 |
| Exact matches on 16 answerable examples | 0 / 16 | 0 / 16 |
| Answerable word-overlap F1 | 0.000 | 0.000 |

![Conditional perplexity and generated-answer quality diagnostics on the same fresh test set](docs/assets/technical_quality.png)

[Vector export](docs/assets/technical_quality.svg) | [Per-example evaluation](evaluation/results/technical_v3/benchmark.json).

Teacher-forced prediction improved, but useful held-out answer generation did not. Overall overlap gains were driven by refusal wording. The **91-fact catalog lookup is a separate system** and its canonical lookup result is not model accuracy.

### Detailed benchmark views

<details>
<summary><strong>Latency distributions, TTFT and TPOT</strong></summary>

![Latency box plots with every measured run, medians and P95 markers](docs/assets/latency_distribution.png)

Boxes show the middle half of observations; points show all 20 measured runs. Whiskers follow the P5/P95 bounds and diamonds mark P95. These are empirical distributions, not confidence intervals; tail estimates are coarse with this sample size. CPU and CUDA panels have independent y-axis ranges.

![Median time to first token and median mean time per output token](docs/assets/token_latency.png)

TTFT measures the first token. TPOT excludes that token and is averaged within each run; the figure shows its median across runs. The two panels use different x-axis ranges, and their quantities should not be stacked.

[Latency SVG](docs/assets/latency_distribution.svg) | [TTFT/TPOT SVG](docs/assets/token_latency.svg) | [Timing samples and P50/P95/P99](evaluation/results/phase17/benchmark.json).

</details>

<details>
<summary><strong>Quantization size, quality and GPU memory</strong></summary>

![CPU quantization serialized state size and conditional answer perplexity](docs/assets/quantization_size_quality.png)

This chart uses the earlier 61-example TechQA test split, not the fresh v3 test. Embeddings and tied output weights remain floating point. Smaller serialized state did not produce faster CPU inference on the measured workload.

![Peak GPU tensor allocation by inference precision and attention backend](docs/assets/gpu_memory.png)

GPU memory is the PyTorch allocator peak during direct inference, not device-wide memory or whole-process memory. CPU state size and GPU peak allocation measure different things.

[Quantization SVG](docs/assets/quantization_size_quality.svg) | [GPU memory SVG](docs/assets/gpu_memory.svg) | [Measured report](evaluation/results/phase17/report.md).

</details>

<details>
<summary><strong>Concurrent requests: throughput and latency</strong></summary>

![In-process API throughput and P50/P95/P99 request latency by concurrent client count](docs/assets/concurrency_scaling.png)

This experiment used 12 requests at each client-count setting and an in-process ASGI client. Per-request latency includes server queueing. It is distinct from the real loopback HTTP load test and does not establish public-network capacity.

[Vector export](docs/assets/concurrency_scaling.svg) | [Raw concurrency measurements](evaluation/results/phase17/benchmark.json).

</details>

<details>
<summary><strong>Architecture ablations and custom CUDA kernel ratios</strong></summary>

![Validation loss across baseline and modern architecture experiments](docs/assets/architecture_comparison.png)

One seed and 16,384 training tokens per variant, with approximately matched baseline/modern parameter counts. These short runs are not a converged quality ranking.

![Heatmap of fused Triton versus PyTorch eager timing ratios across shapes and precisions](docs/assets/cuda_kernel_heatmap.png)

The ratio is **PyTorch eager time / Triton eager time**: above one means faster Triton execution; below one means a regression. The heatmap preserves the slower small FP32 SwiGLU cases. These operation-level experiments exclude GEMMs and do not establish end-to-end token-throughput improvements. CUDA Graph timings are available in the linked report.

[Architecture SVG](docs/assets/architecture_comparison.svg) | [Kernel SVG](docs/assets/cuda_kernel_heatmap.svg) | [Architecture report](evaluation/modern_architecture_report.md) | [Kernel/graph measurements](evaluation/results/cuda_kernels/report.md).

</details>

### Reproduce the figures

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-release.txt
.\.venv\Scripts\python.exe -m evaluation.render_benchmark_charts
```

The renderer uses tracked JSON/CSV files and requires no model checkpoint, downloaded dataset or GPU. It writes ten **PNG + SVG** figure pairs and a provenance manifest under `docs/assets/`. Rendering does not retrain the model or rerun benchmarks.

## Tests and deployment

### Focused checks

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest evaluation/test_production_api.py evaluation/test_training_infrastructure.py evaluation/test_thermal_training.py evaluation/test_technical_v3_data.py evaluation/test_technical_retrieval.py -q
```

The [v3 test artifact](evaluation/results/technical_v3/tests.xml) records 26 focused checks from the broader local run. CUDA-only tests skip on unsupported hardware; optional Triton checks need `requirements-kernels.txt`.

### Docker and CI/CD

```powershell
$env:MINIGPT_API_KEYS = "replace-with-your-own-random-key"
docker compose up --build -d
```

[Compose](compose.yaml) currently mounts the older local `experiments/quality_full/minigpt-medium_sft_checkpoint.pt`. To serve the downloaded v3 checkpoint, change its bind-mount source to the `.pt` file prepared above and keep tokenizer/config aligned. The CPU image runs as a non-root user and Compose binds it to localhost.

[Container validation](evaluation/results/production/container_validation.json) passed health, authentication, generation, metrics, non-root and read-only checkpoint checks. The [GitHub workflow](.github/workflows/ci.yml) tests/builds containers and publishes SHA/latest images to GHCR on main. Image delivery does not deploy a running host.

NVIDIA Nsight Systems [captured CUDA/NVTX activity](evaluation/results/cuda_kernels/nvidia_profile.json). Nsight Compute hardware counters were [denied by host permissions](evaluation/results/cuda_kernels/nvidia_ncu.json). The [CUDA guide](docs/cuda_kernel_guide.md) describes the capture tools and experiment scope.

## Project structure

```text
MINI-GPT/
├── api/             # HTTP routes, access controls and metrics
├── configs/         # Model, training and experiment settings
├── data/            # Preparation, authored seeds and attributed catalog
├── docs/            # Architecture, methodology, model cards and charts
├── evaluation/      # Quality, performance, profiling and tests
│   └── results/     # Tracked measurements and validation evidence
├── frontend/        # React + TypeScript playground
├── inference/       # Generation, scheduling and optional Triton kernels
├── model/           # Transformer components and cache storage
├── tokenizer/       # Custom byte-level BPE
└── training/        # Pretraining, SFT/LoRA and thermal controls
```

## Documentation

| Topic | Reference |
|---|---|
| Scope and progress | [Plan](plan.md) · [Checklist](checklist.md) |
| Implementation sequence | [Build order and stage checks](docs/build_order.md) |
| Architecture | [Detailed diagrams](docs/architecture.md) |
| Training | [Methodology](docs/training_methodology.md) · [Verification](evaluation/training_infrastructure_report.md) |
| Latest local model | [QA model card](docs/qa_recovery_model_card.md) · [Training and replay](docs/qa_recovery.md) · [Startup](docs/local_qa_playground.md) |
| Technical adaptation | [v2 results](evaluation/results/technical_v2/report.md) · [v3 results](evaluation/results/technical_v3/report.md) |
| Evaluation | [Benchmark methodology](docs/benchmark_methodology.md) |
| Serving | [Runtime](evaluation/inference_runtime_report.md) · [Production API](evaluation/production_readiness_report.md) |
| Model release | [v3 model card](docs/technical_v3_model_card.md) · [Upload receipt](evaluation/results/technical_v3/huggingface_upload.json) |
| Provenance | [Sources and terms](DATA_SOURCES.md) |
| Presentation | [Measured resume bullets](docs/resume_bullets.md) |

## Limitations and licensing

- The model hallucinates, produces malformed API names and can refuse answerable questions. Generated commands require review.
- Catalog coverage is finite. Query-term coverage is a heuristic, not a probability of correctness.
- Training/evaluation sets are small and partly synthetic. Source-page separation does not establish broad technical generalization.
- Benchmarks describe specific hardware, settings and sample counts. Kernel microbenchmarks do not establish end-to-end model speedups.
- A repository-level `LICENSE` file has not been added. Dataset, dependency and model-weight terms are separate; consult [DATA_SOURCES.md](DATA_SOURCES.md) and the [model card](docs/technical_v3_model_card.md).

The checkpoint is published for education and reproducibility. Reliable generated technical answers remain an open goal. The project demonstration video is deferred.
