# MiniGPT

MiniGPT is an educational, end-to-end project for building a small GPT-style decoder-only Transformer from scratch with PyTorch. The project is designed to make the language-model pipeline practical to study: prepare text data, train a tokenizer, implement and pretrain a model, fine-tune it, evaluate generation, and serve it through an API and playground.

The initial target is a model of about 14 million parameters. The project plan targets an RTX 3050 with 8 GB VRAM and 32 GB RAM, but actual requirements depend on sequence length, batch size, precision, and training settings. Start with the debug configuration and measure resource use before scaling up.

## Project status

This repository is in active development. The data loader supports local text, JSON, and JSONL files, plus the downloaded TinyStories dataset; it normalizes text and removes blank and duplicate documents by default. Model training, evaluation, a FastAPI inference service, and a React playground are implemented. See [`plan.md`](plan.md) for the full product requirements and [`checklist.md`](checklist.md) for tracked milestones.


## Architecture, training and model release

- [Detailed system diagrams](docs/architecture.md)
- [Training and fine-tuning methodology](docs/training_methodology.md)
- [Model card and limitations](MODEL_CARD.md)
- [Benchmark methodology and evidence](docs/benchmark_methodology.md)
- [Measured resume bullets](docs/resume_bullets.md)
- [Prepared Hugging Face release and upload steps](docs/huggingface_release.md)

The [technical-v3 research checkpoint](https://huggingface.co/Dhanushkumaramk/minigpt-techqa/tree/main/technical-v3) is published on Hugging Face with verified weight hashes. The older inference-only package is also available locally under `experiments/hf_release/`. The demonstration video is deferred.

## Benchmark comparison charts

![Direct inference throughput by device and backend](docs/assets/inference_throughput.png)

The CPU and CUDA panels identify different devices. Twenty fixed-prompt runs with
24 output tokens each exclude tokenization and network overhead. INT8/INT4 reduced
weight storage but were slower than FP32 on this CPU workload.

![CPU quantization size and test perplexity](docs/assets/quantization_size_quality.png)

The quality axis is conditional answer-token perplexity on 61 TechQA test examples,
not semantic answer accuracy. All formats had zero exact answer matches.

![Short matched-budget architecture comparison](docs/assets/architecture_comparison.png)

One seed, 16,384 training tokens per variant, approximately matched baseline/modern
parameter counts. These short runs do not establish converged quality rankings.
Regenerate the figures with `python -m evaluation.render_benchmark_charts` after
installing `requirements-release.txt`.

## Model configurations

| File | Layers | Hidden size | Heads | Context | Approx. parameters |
|---|---:|---:|---:|---:|---:|
| [`configs/debug.yaml`](configs/debug.yaml) | 2 | 128 | 4 | 128 | 1.5M |
| [`configs/small.yaml`](configs/small.yaml) | 4 | 256 | 4 | 256 | 5.3M |
| [`configs/medium.yaml`](configs/medium.yaml) | 6 | 384 | 6 | 256 | 13.9M |
| [`configs/large.yaml`](configs/large.yaml) | 8 | 512 | 8 | 512 | 29.7M |

The debug, small, medium, and large baseline configurations use an 8,192-token vocabulary, four-times-width feed-forward layers, learned positional embeddings, GELU, LayerNorm, and tied input/output embeddings.

The model YAMLs expose five swappable architecture choices: `positional_encoding` (`learned` or `rope`), `normalization` (`layernorm` or `rmsnorm`), `feedforward_type` (`mlp` or `swiglu`), `attention_backend` (`manual` or `sdpa`), and `num_kv_heads` (a positive divisor of `num_heads`; omitted for ordinary multi-head attention). Defaults preserve the original architecture and checkpoint weights. [`configs/experimental.yaml`](configs/experimental.yaml) is a small debug-sized example that enables RoPE, RMSNorm, SwiGLU, GQA, and PyTorch scaled dot-product attention together. For useful comparisons, change one option at a time and train a checkpoint using that config; configurations that change parameter shapes cannot load checkpoints from a different architecture.

## Requirements

- Python 3.11
- Packages listed in [`requirements.txt`](requirements.txt)
- Git
- A CUDA-capable GPU is optional; the installed PyTorch build may be CPU-only depending on how PyTorch was installed.

## Setup

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run the environment's Python directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

To check the interpreter and PyTorch device support:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

For NVIDIA GPU training on Windows with CUDA 12.8, install the GPU build after the core dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU detected')"
```

The GPU requirements use the official [PyTorch CUDA 12.8 wheel index](https://download.pytorch.org/whl/cu128). Confirm `torch.cuda.is_available()` prints `True` before starting a long training run.

## Planned workflow

1. Prepare and deduplicate TinyStories or another documented text dataset.
2. Create reproducible training, validation, and test splits.
3. Train and save the custom BPE tokenizer.
4. Implement and check the debug model before training larger variants.
5. Pretrain, save checkpoints, and track experiments.
6. Add supervised fine-tuning and optional LoRA experiments.
7. Implement generation, evaluation, and KV caching.
8. Serve generation through the FastAPI service, then build the frontend playground.

Commands for these stages will be added as the corresponding modules are implemented.

## Technical Q&A fine-tuning

The project includes NVIDIA's [TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval) technical-support questions with their source documentation. Its dataset card declares Apache-2.0. The preparation script excludes unanswerable or incomplete rows, normalizes and deduplicates records, caps full prompts at 190 tokenizer tokens, then creates reproducible 80/10/10 train, validation, and test files with seed 42. The raw source and processed files are ignored by Git; the source and preparation details are recorded in [`DATA_SOURCES.md`](DATA_SOURCES.md).

Prepare or refresh the dataset:

```powershell
.\.venv\Scripts\python.exe -m data.prepare_techqa --seed 42 --max-context-tokens 96 --prompt-token-limit 190
```

Fine-tune the TinyStories medium checkpoint on GPU when CUDA is available:

```powershell
.\.venv\Scripts\python.exe -m training.sft `
  data/processed/techqa/train.jsonl `
  tokenizer/tokenizer.json `
  experiments/tinystories_medium_gpu_continuation/minigpt-medium_checkpoint.pt `
  --validation-dataset data/processed/techqa/validation.jsonl `
  --model-config configs/medium.yaml `
  --sft-config configs/sft_techqa.yaml `
  --output-dir experiments/techqa_medium_sft_v2
```

The 61-example test split was evaluated after fine-tuning. Validation loss fell from 4.78 to 4.37 over three epochs, but generated answers on the held-out set repeated fragments and were not usable. Results are in `experiments/techqa_medium_sft_v2/test_generation.json` (local experiment artifacts are ignored by Git). The playground therefore also has an opt-in **Search local TechQA support answers** option. On API startup, the server loads `data/raw/techqa/train.json` when present (override with `MINIGPT_TECHQA_PATH`). It retrieves a matching answer from the local TechQA records and displays its source; when there is no strong question-term match, generation falls back to the selected model. Retrieval only covers topics present in TechQA and is not general technical knowledge.

### Technical quality benchmark

Compare the matched full-fine-tuning and rank-8 LoRA runs, tune decoding on validation data, evaluate once on the held-out test split, and measure training-catalog retrieval coverage:

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark_technical_quality
```

The tracked report and machine-readable results are in [`evaluation/results/technical_quality/`](evaluation/results/technical_quality/report.md). The benchmark uses lexical overlap and repetition proxies, so inspect its per-example generations before interpreting them as semantic answer-quality scores. Retrieval term coverage is a confidence heuristic, not a calibrated probability.

### Continue pretraining on technical documents

Build technical-document splits and add a reproducible TinyStories replay sample:

```powershell
.\.venv\Scripts\python.exe -m data.prepare_techqa_pretraining --seed 42 --story-replay-documents 1500
```

`data/prepare_techqa_pretraining.py` extracts the TechQA documentation passages, reserves documents associated with QA validation/test examples, deduplicates identical passages across splits, and includes general-text replay in the training split. The existing story-trained tokenizer and model vocabulary are preserved.

Continue from the medium TinyStories checkpoint. `--initialize-from` loads model weights only and starts a fresh optimizer and schedule; `--resume-from` remains for resuming an interrupted run.

```powershell
.\.venv\Scripts\python.exe -m training.pretrain `
  data/processed/techqa_pretraining/dataset `
  tokenizer/tokenizer.json `
  --model-config configs/medium.yaml `
  --training-config configs/technical_continuation.yaml `
  --output-dir experiments/technical_continuation `
  --train-documents 50000 `
  --validation-documents 10000 `
  --max-steps 2000 `
  --seed 42 `
  --initialize-from experiments/tinystories_medium_gpu_continuation/minigpt-medium_checkpoint.pt
```

Measure held-out technical document loss and generation before and after continuation with `evaluation.evaluate_lm` and `evaluation.evaluate_generation`, using the same test splits and settings. Keep the TechQA question test split out of training.

The completed run used 377 technical training documents plus 1,500 TinyStories replay documents, 43 technical validation documents, and 60 held-out technical test documents. Test-document perplexity fell from 1,685.8 to 337.7. However, generated QA answers still performed poorly: EOS stopping and reference-answer overlap both declined. See [`evaluation/technical_continuation_report.md`](evaluation/technical_continuation_report.md) for the matched benchmark results. Keep this checkpoint experimental; the current playground continues to use its existing checkpoint and retrieval option.

## Run the FastAPI service

Set the checkpoint, tokenizer, and model configuration paths, then launch Uvicorn from the repository root:

```powershell
$env:MINIGPT_CHECKPOINT = "experiments/assistant_sft_ai_focused/minigpt-medium_sft_checkpoint.pt"
$env:MINIGPT_TOKENIZER = "tokenizer/tokenizer.json"
$env:MINIGPT_MODEL_CONFIG = "configs/medium.yaml"
python -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```

The model and tokenizer load once during startup. Available endpoints are `GET /health`, `GET /model`, `POST /generate`, `POST /chat`, `POST /tokenize`, and `POST /generate/stream` (Server-Sent Events). Requests are bounded by the configured model context and generation limits; generation responses include prompt/generated token counts, elapsed time, throughput, and finish reason. Set `MINIGPT_CHECKPOINT`, `MINIGPT_TOKENIZER`, and optionally `MINIGPT_MODEL_CONFIG` to serve another compatible checkpoint. Full SFT checkpoints can be served; LoRA adapter-only files need to be merged into a full model checkpoint first.

## Run the React playground

Start the FastAPI service first using the steps above. In another PowerShell terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite address shown in the terminal (normally `http://127.0.0.1:5173`). The frontend uses React, TypeScript, Tailwind CSS, shadcn/ui-compatible configuration and components, Lucide icons, and Recharts. The Vite development server proxies `/api` requests to FastAPI on port 8000. The workspace contains a streaming model playground, a token ID visualizer, training and benchmark reports, and a model information page. Build static production assets with `npm run build` from `frontend/`.


## Loading local documents

`data/load_documents.py` loads UTF-8 `.txt`, `.json`, and `.jsonl` files, plus Hugging Face datasets saved with `save_to_disk`, into a list of text documents. A text file is one document. JSON can contain one record, a list, or a `{"data": [...]}` object; records can be strings or objects with a `text` field. JSONL accepts one string or object per nonblank line. Use `text_field` when your JSON or dataset uses a different key.

Loaded documents are normalized to Unicode NFC by default. Repeated whitespace, including tabs and newlines, is collapsed to single spaces, and leading/trailing whitespace is removed. Blank documents and exact duplicates (after normalization) are removed by default; the first copy is kept. Set `remove_duplicates=False` to preserve repeats. To get removal counts, call `clean_documents` directly.

```python
from data.load_documents import clean_documents, load_documents

# Load one file, or all supported files from a directory.
documents = load_documents("data/raw/my_corpus")

# Recursively include subdirectories and use a custom JSON field.
documents = load_documents("data/raw/my_corpus", recursive=True, text_field="content")

# Load the downloaded TinyStories training split; text is normalized by default.
stories = load_documents("data/raw/tinystories")

# If you already have documents and want cleaning counts:
unique_stories, stats = clean_documents(stories)
```

### Create train, validation, and test splits

For the downloaded TinyStories dataset, keep its published validation split and create train/test splits from its published training split:

```powershell
python -m data.split_dataset data/raw/tinystories data/processed/tinystories --huggingface-dataset --seed 42
```

The command saves a Hugging Face dataset with `train`, `validation`, and `test` splits under `data/processed/tinystories/dataset/`, plus `statistics.json`. It removes empty and duplicate text and excludes training documents that also occur in the source validation split. For local `.txt`, `.json`, or `.jsonl` inputs, omit `--huggingface-dataset`; add `--recursive` to scan subfolders. Change `--seed` to reproduce a different shuffle.

### Train the educational BPE tokenizer

The tokenizer uses UTF-8 bytes as its base vocabulary, so it can represent any Unicode text. It learns frequent adjacent-byte merges and treats configured special tokens atomically. Train it using only the prepared training split:

```powershell
.\.venv\Scripts\python.exe -m tokenizer.train data/processed/tinystories/dataset tokenizer/tokenizer.json --vocab-size 8192 --min-frequency 2 --max-documents 50000 --seed 42
```

The seeded command selects up to 50,000 documents from the training split for this educational implementation. The full prepared dataset remains available for model training. Load and use the saved tokenizer with:

```python
from tokenizer import BytePairTokenizer

tokenizer = BytePairTokenizer.load("tokenizer/tokenizer.json")
token_ids = tokenizer.encode("Hello, MiniGPT!", add_bos=True, add_eos=True)
text = tokenizer.decode(token_ids)
```

The tokenizer implementation and defaults are in [`tokenizer/bpe.py`](tokenizer/bpe.py) and [`configs/tokenizer.yaml`](configs/tokenizer.yaml).

### Measure tokenizer efficiency

Evaluate a seeded sample from each saved split and write a JSON report:

```powershell
.\.venv\Scripts\python.exe -m tokenizer.evaluate data/processed/tinystories/dataset tokenizer/tokenizer.json evaluation/results/tokenizer_efficiency.json --max-documents 1000 --seed 42
```

The report includes token counts, characters and UTF-8 bytes per token, exact round-trip accuracy, and encoding/decoding throughput. On the recorded 1,000-document samples, this 8,192-token tokenizer achieved 100% exact round-trip accuracy and averaged about 2.48 UTF-8 bytes per token. Encoding throughput ranged from about 299,000 to 351,000 tokens per second on this machine; treat timing as machine-specific. Full per-split results are in [`evaluation/results/tokenizer_efficiency.json`](evaluation/results/tokenizer_efficiency.json).

## Next-token dataset loader

Encode a prepared split to a compact binary token stream. The example below encodes the training split only:

```powershell
.\.venv\Scripts\python.exe -m data.prepare_token_stream data/processed/tinystories/dataset train tokenizer/tokenizer.json data/tokenized/train.bin
```

Then create input/target batches. Each target contains the same token sequence shifted one position to the left relative to its input:

```python
import numpy as np
from data.dataset import NextTokenDataset, create_dataloader

dataset = NextTokenDataset(
    "data/tokenized/train.bin",
    context_length=128,
    dtype=np.uint16,
)
loader = create_dataloader(dataset, batch_size=32, shuffle=True)
input_ids, target_ids = next(iter(loader))
```

Token files are memory-mapped, so the full token stream is not loaded into RAM. Prepare validation and test files separately by replacing `train` with the desired split; use `shuffle=False` when creating evaluation loaders.

## Training loop

`training.Trainer` runs next-token cross-entropy training and validation. Supply a shuffled training loader, an unshuffled validation loader, and a PyTorch optimizer:

```python
import torch
from data.dataset import NextTokenDataset, create_dataloader
from model import GPTConfig, GPTModel
from training import (
    Trainer,
    MetricsLogger,
    create_adamw,
    create_warmup_cosine_scheduler,
    metrics_as_dicts,
)

config = GPTConfig.from_yaml("configs/debug.yaml")
model = GPTModel(config)
train_data = NextTokenDataset("data/tokenized/train.bin", config.context_length)
validation_data = NextTokenDataset("data/tokenized/validation.bin", config.context_length)
train_loader = create_dataloader(train_data, batch_size=4, shuffle=True)
validation_loader = create_dataloader(validation_data, batch_size=4, shuffle=False)
optimizer = create_adamw(model, learning_rate=3e-4, weight_decay=0.1)
scheduler = create_warmup_cosine_scheduler(
    optimizer,
    warmup_steps=100,
    total_steps=1000,
    min_learning_rate=3e-5,
)

trainer = Trainer(
    model,
    optimizer,
    scheduler=scheduler,
    max_grad_norm=1.0,
    gradient_accumulation_steps=8,
    precision="auto",
    device="auto",
)
logger = MetricsLogger(
    "experiments/run_001/metrics.jsonl",
    "experiments/run_001/metrics.csv",
)
history = trainer.fit(train_loader, validation_loader, epochs=1, logger=logger)
print(metrics_as_dicts(history))
```

Gradient accumulation combines eight micro-batches into one optimizer update and also handles a final incomplete group. `precision="auto"` selects CUDA BF16 when supported, otherwise CUDA FP16 with gradient scaling; it uses FP32 on CPU. You can request `"fp16"`, `"bf16"`, or `"fp32"` explicitly where supported.

The logger appends training/validation loss, learning rate, tokens per second, training/epoch duration, and peak CUDA memory to JSONL and CSV. Peak GPU memory is `null` when running on CPU.

## Instruction/response examples

`data/instructions.py` validates source JSON or JSONL records with `instruction`, optional `input`, and `output` fields. It normalizes and deduplicates them, then writes JSONL records containing the separate `prompt` and `response` fields plus the full chat-formatted `text`:

```powershell
.\.venv\Scripts\python.exe -m data.instructions data/instructions_seed.jsonl data/instructions_prepared.jsonl
```

The prepared examples use the PRD format: `<bos>`, `<user>`, `<assistant>`, and `<eos>`. The included seed examples are project-authored and cover short story writing, rewriting, sentence completion, context-based answering, and formatting. The separate prompt and response fields are intended for the later SFT step that masks prompt tokens from the loss. `data/instructions_ai_prepared.jsonl` adds 57 original basic question-and-answer examples. `data/instructions_ai_focused_prepared.jsonl` repeats the exact “what is ai” example 30 times to make this specific demonstration answer reliable; it is a narrow educational dataset, not broad assistant training.

### Supervised fine-tuning

Start SFT from a pretrained model checkpoint. `InstructionSFTDataset` keeps prompt tokens in the model input but sets their target labels to `-100`; PyTorch cross-entropy ignores those labels, so loss trains on the response (including EOS) only.

```powershell
.\.venv\Scripts\python.exe -m training.sft data/instructions_prepared.jsonl tokenizer/tokenizer.json experiments/medium_run/minigpt-medium_checkpoint.pt --model-config configs/medium.yaml --sft-config configs/sft.yaml --output-dir experiments/sft_run
```

The command creates a seeded train/validation split, logs metrics, and saves a fine-tuned checkpoint. The recorded five-example CPU demonstration decreased train loss from 75.03 to 65.31 and validation loss from 77.97 to 72.06 over three epochs. Use a larger curated instruction dataset for useful instruction-following behavior; this tiny example only demonstrates the pipeline.

Compare the pretrained and SFT checkpoints on the same held-out prompt with greedy decoding:

```powershell
.\.venv\Scripts\python.exe -m evaluation.compare_sft data/instructions_prepared.jsonl tokenizer/tokenizer.json experiments/medium_run/minigpt-medium_checkpoint.pt experiments/sft_run/minigpt-medium_sft_checkpoint.pt evaluation/results/sft_comparison.json --model-config configs/medium.yaml --seed 42 --max-new-tokens 16
```

The recorded comparison in [`evaluation/results/sft_comparison.json`](evaluation/results/sft_comparison.json) is a historical five-example CPU experiment and does not show an SFT quality improvement. For the GPU TinyStories checkpoint, train the focused question-answer demonstration with:

```powershell
.\.venv\Scripts\python.exe -m training.sft data/instructions_ai_focused_prepared.jsonl tokenizer/tokenizer.json experiments/tinystories_medium_gpu_continuation/minigpt-medium_checkpoint.pt --model-config configs/medium.yaml --sft-config configs/sft_ai_focused.yaml --output-dir experiments/assistant_sft_ai_focused
```

This produces `experiments/assistant_sft_ai_focused/minigpt-medium_sft_checkpoint.pt`. It can answer the exact “what is ai” prompt in the playground; its small model and focused examples do not establish broad question-answering ability.

#### LoRA parameter-efficient fine-tuning

The SFT runner supports optional LoRA adapters on each decoder block's fused QKV and output attention projections. The pretrained weights are frozen; only the low-rank adapter matrices are optimized. Use the defaults in [`configs/lora.yaml`](configs/lora.yaml):

```powershell
.\.venv\Scripts\python.exe -m training.sft data/instructions_prepared.jsonl tokenizer/tokenizer.json experiments/medium_run/minigpt-medium_checkpoint.pt --model-config configs/medium.yaml --sft-config configs/sft.yaml --output-dir experiments/lora_run --lora-rank 8 --lora-alpha 16
```

The run writes an adapter-only checkpoint that references the base pretrained checkpoint, plus metrics and `run.json` with trainable and total parameter counts. On MiniGPT-M, rank 8 adapters add 110,592 trainable parameters out of 13,891,584 total (about 0.80% trainable). This is a parameter-count demonstration on the same tiny instruction dataset; it does not establish a quality improvement over full SFT.

## Autoregressive generation

`inference.generation.generate_tokens` repeatedly feeds the current context to the model, selects the highest-scoring next token, and appends it. It can stop at EOS and caps generation at the model context length. `generate_text` provides a tokenizer-aware helper; the current baseline uses greedy decoding.

Generate a continuation from a saved checkpoint:

```powershell
.\.venv\Scripts\python.exe -m inference.generate experiments/medium_run/minigpt-medium_checkpoint.pt tokenizer/tokenizer.json "Once upon a time" --model-config configs/medium.yaml --max-new-tokens 64
```

The checkpoint and tokenizer must use the same model configuration and vocabulary. Generation stops when it produces the tokenizer's `<eos>` token or reaches `--max-new-tokens`; the model context length is also a hard upper limit. Greedy decoding is the default. For stochastic sampling, set a positive temperature and optionally restrict candidates or discourage repeats:

```powershell
.\.venv\Scripts\python.exe -m inference.generate experiments/medium_run/minigpt-medium_checkpoint.pt tokenizer/tokenizer.json "Once upon a time" --max-new-tokens 64 --temperature 0.8 --top-k 40 --top-p 0.9 --repetition-penalty 1.1 --seed 42
```

Temperature `0` selects greedy decoding. `top-k` keeps the highest-scoring K choices; `top-p` keeps the smallest high-probability set whose cumulative probability reaches P; repetition penalty adjusts logits of tokens already present. The seed makes sampled output reproducible on the same device and software setup.

KV caching is enabled by default: the prompt is processed once, then each decoding step reuses per-layer keys and values and processes only the newest token. Pass `--no-kv-cache` to use the full-context reference path. In a seven-run CPU comparison on the existing medium checkpoint, both paths returned the same eight generated token IDs; median time was 41.27 ms with caching and 54.23 ms without it. This short, machine-specific measurement is only a smoke benchmark; longer generations and GPU hardware may show different speedups.

Benchmark latency, throughput, and memory on a saved checkpoint with:

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark_generation experiments/medium_run/minigpt-medium_checkpoint.pt tokenizer/tokenizer.json evaluation/results/generation_benchmark.json --model-config configs/medium.yaml --prompt "Once upon a time" --max-new-tokens 32 --repeats 5 --seed 42
```

The report stores the complete model configuration, checkpoint/tokenizer paths, prompt, decoding options, seed, and per-mode median/min/max latency and tokens per second. CUDA runs also record measured peak allocated and reserved memory. On CPU, it records exact model parameter bytes and an estimated KV-cache tensor size because PyTorch does not provide a portable CPU tensor allocator peak. The recorded five-run CPU benchmark generated 32 tokens at a median 143.24 tokens/s without caching and 222.34 tokens/s with caching; the estimated cache was 700,416 bytes. See [`evaluation/results/generation_benchmark.json`](evaluation/results/generation_benchmark.json); benchmark results are machine-specific.

Run the combined training/inference benchmark on the saved medium checkpoint and token stream:

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark_performance experiments/medium_run/minigpt-medium_checkpoint.pt experiments/medium_run/tokens/train.bin tokenizer/tokenizer.json evaluation/results/performance_benchmark.json --model-config configs/medium.yaml --batch-size 2 --train-steps 5 --learning-rate 0.0003 --max-new-tokens 32 --inference-repeats 5 --prompt "Once upon a time" --seed 42
```

The training section reports update time and token throughput after one warm-up update. Inference compares greedy decoding with and without KV caching. This saved report is a historical CPU-only benchmark, so it has null CUDA peaks and records exact model parameter bytes plus estimated cache bytes. The current environment has CUDA-enabled PyTorch and an RTX 3050. The recorded run processed training tokens at 1,909 tokens/s; inference measured 142.90 tokens/s without caching and 208.66 tokens/s with caching. Full settings and results are in [`evaluation/results/performance_benchmark.json`](evaluation/results/performance_benchmark.json) and its CSV companion.

Compare recorded performance and fine-tuning experiments in JSON and CSV:

```powershell
.\.venv\Scripts\python.exe -m evaluation.compare_experiments evaluation/results/performance_benchmark.json experiments/sft_run/run.json experiments/lora_run/run.json evaluation/results/experiment_comparison.json
```

The report compares cached/uncached throughput and full SFT/LoRA parameter counts and validation losses. In this run, KV caching increased throughput by about 46%; rank-8 LoRA trained 110,592 parameters versus 13,891,584 for full SFT (99.2% fewer), while its validation loss was higher (81.73 versus 72.06). This is a five-example exploratory SFT run, so the loss difference is not a reliable quality conclusion. FP16 was unavailable in this historical CPU-only benchmark; the current training environment uses CUDA-enabled PyTorch on the RTX 3050. Results are in [`evaluation/results/experiment_comparison.json`](evaluation/results/experiment_comparison.json) and [`evaluation/results/experiment_comparison.csv`](evaluation/results/experiment_comparison.csv).

Change one architecture component per experiment using the reproducible comparison runner:

```powershell
.\.venv\Scripts\python.exe -m evaluation.compare_architectures data/processed/tinystories/dataset tokenizer/tokenizer.json evaluation/results/architecture_component_comparison.json --base-config configs/debug.yaml --training-config configs/architecture_experiment_training.yaml --output-dir experiments/architecture_comparison --train-documents 128 --validation-documents 16 --max-steps 4 --seed 42
```

This runs a baseline and four variants, changing only one of `positional_encoding` (RoPE), `normalization` (RMSNorm), `feedforward_type` (SwiGLU), or `attention_backend` (SDPA). All runs use the same seeded train/validation document indices, tokenizer file hash, debug model dimensions, optimizer settings, and 1,024 target-token training budget (four micro-batches × batch size two × context length 128). The report includes hashes for the sampled indices and text, model config, train/validation loss, throughput, duration, and GPU memory where available. The recorded validation-loss deltas were +24.23 (RoPE), +0.19 (RMSNorm), +3.94 (SwiGLU), and effectively 0 (SDPA) relative to the baseline. With only two optimizer updates these numbers are noisy pipeline comparisons, not conclusions about which architecture is better. Results are saved in [`evaluation/results/architecture_component_comparison.json`](evaluation/results/architecture_component_comparison.json) and CSV.

### Calculate validation/test loss and perplexity

Evaluate a reproducible sample from both saved splits and write JSON and CSV reports:

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_lm data/processed/tinystories/dataset tokenizer/tokenizer.json experiments/medium_run/minigpt-medium_checkpoint.pt evaluation/results/lm_metrics.json --model-config configs/medium.yaml --max-documents 256 --batch-size 8 --seed 42
```

Omit `--max-documents` to evaluate every document in both splits. Loss is token-weighted cross-entropy; perplexity is `exp(loss)`. The report records model configuration, checkpoint and tokenizer paths, split and text-field selection, sampling settings, and seed. The recorded seeded 256-document-per-split CPU sample scored validation loss 66.20 (perplexity `5.64e28`) and test loss 66.21 (perplexity `5.71e28`). These very high values reflect the model's short, exploratory pretraining run and do not indicate useful language-model quality. Results and token counts are in [`evaluation/results/lm_metrics.json`](evaluation/results/lm_metrics.json) and [`evaluation/results/lm_metrics.csv`](evaluation/results/lm_metrics.csv).

### Inspect generated text quality signals

Run greedy generation for each prepared prompt and record the text, EOS/length stop reason, repeated-word and trigram rates, lexical overlap with the prompt and reference response, and basic readability signals:

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_generation data/instructions_prepared.jsonl tokenizer/tokenizer.json experiments/medium_run/minigpt-medium_checkpoint.pt evaluation/results/generation_quality.json --model-config configs/medium.yaml --max-new-tokens 16 --seed 42
```

These overlap and readability measures are transparent heuristics, not semantic coherence judgments. Reports include the model configuration, checkpoint/tokenizer/dataset, decoding controls, EOS behavior, and seeded example selection. In the recorded five-prompt run, all continuations were whitespace-only, all stopped at the 16-token limit, and none emitted EOS. The result indicates that the current checkpoint is not yet generating useful text. Per-prompt details and aggregate heuristic metrics are in [`evaluation/results/generation_quality.json`](evaluation/results/generation_quality.json) and [`evaluation/results/generation_quality.csv`](evaluation/results/generation_quality.csv).

### Run a debug pretraining session

Run a small reproducible end-to-end session before attempting longer training:

```powershell
.\.venv\Scripts\python.exe -m training.pretrain data/processed/tinystories/dataset tokenizer/tokenizer.json --model-config configs/debug.yaml --training-config configs/training.yaml --output-dir experiments/debug_run --train-documents 128 --validation-documents 16 --max-steps 8 --seed 42
```

This samples only from the prepared train and validation splits, uses the configured debug model, and writes token streams, a checkpoint, run metadata, and JSONL/CSV metrics under `experiments/debug_run/`. The recorded CPU run had train loss 93.48 and validation loss 95.88 after eight micro-batches; this short run checks that the pipeline executes, not that training has converged.

Run a bounded MiniGPT-M session with the recommended medium configuration:

```powershell
.\.venv\Scripts\python.exe -m training.pretrain data/processed/tinystories/dataset tokenizer/tokenizer.json --model-config configs/medium.yaml --training-config configs/training.yaml --output-dir experiments/medium_run --train-documents 256 --validation-documents 32 --max-steps 40 --seed 42
```

The initial CPU smoke run trained the 13,891,584-parameter MiniGPT-M for only 40 micro-batches and is not useful for generation. A later CUDA run used 50,000 TinyStories documents for 625 optimizer updates, then continued on 100,000 documents for 3,125 updates; validation loss reached 1.79. Its checkpoint is under the ignored `experiments/tinystories_medium_gpu_continuation/` directory. The medium model is still small and TinyStories-focused; use the chat fine-tune section below for the narrow AI question-answer demonstration.

### Resume training from a checkpoint

The pretraining runner saves model, optimizer, scheduler, gradient-scaler, RNG, and batch-position state at each configured checkpoint interval. The training loader uses a fixed order so completed micro-batches can be skipped on resume. For frequent checkpoints during a short run, pass `--checkpoint-interval 1`:

```powershell
.\.venv\Scripts\python.exe -m training.pretrain data/processed/tinystories/dataset tokenizer/tokenizer.json --model-config configs/medium.yaml --training-config configs/training.yaml --output-dir experiments/medium_run --train-documents 256 --validation-documents 32 --max-steps 40 --checkpoint-interval 1 --seed 42
```

If interrupted, rerun with the same arguments and add `--resume-from experiments/medium_run/minigpt-medium_checkpoint.pt`. The checkpoint is refreshed after optimizer updates and again after validation completes.

## Track and compare experiment runs

Pretraining and SFT/LoRA runs receive a timestamped unique experiment ID. Each output directory stores `run.json`, `model_config.json`, `training_config.json`, `dataset_config.json`, metrics in JSONL/CSV, a checkpoint or adapter, and a generated sample in `samples.json`. The training runners refuse to overwrite an output directory that already has a completed `run.json`; choose a new `--output-dir` for a new experiment. Resumed pretraining retains the ID saved in its checkpoint.

Compare run manifests side by side:

```powershell
.\.venv\Scripts\python.exe -m evaluation.compare_runs experiments/tracking_smoke_02/run.json experiments/tracking_sft_smoke/run.json experiments/tracking_lora_smoke/run.json experiments/tinystories_medium_gpu_continuation/run.json experiments/assistant_sft_ai_focused/run.json evaluation/results/run_comparison.json
```

The command writes JSON with the full run records and CSV with comparable loss, learning-rate, throughput, duration, memory, parameter-count, checkpoint, and sample fields. Older run manifests without IDs are assigned stable path-derived `legacy-...` IDs in comparison output; new runs save their own IDs and configuration snapshots.
## Data sources and licenses

Dataset licenses apply to the data, not automatically to the MiniGPT code. Review the license and usage terms for each specific dataset configuration before downloading, using, or redistributing it. Keep the source, revision/configuration, license, and any required attribution with the recorded dataset metadata. See [`DATA_SOURCES.md`](DATA_SOURCES.md) for the current data-source register.

## License

The MiniGPT project plan specifies MIT for original project code. A `LICENSE` file should be added before distributing the repository. Dataset and third-party component terms remain separate and must be followed independently.





## Modern architecture comparison

The [matched-budget report](evaluation/modern_architecture_report.md) compares the baseline, individual component changes, and the combined modern configuration. Reproduce it with:

```powershell
.\.venv\Scripts\python.exe -m evaluation.compare_architectures data/processed/tinystories/dataset tokenizer/tokenizer.json evaluation/results/modern_architecture_comparison.json --max-steps 64 --train-documents 256 --validation-documents 32
```

## Phase 17 benchmarks

The [benchmark report](evaluation/results/phase17/report.md) records TTFT, TPOT, latency percentiles, GPU memory, training/inference throughput, quantization size and quality, and concurrent API throughput. JSON preserves timing samples and per-example outputs; CSV summaries are saved alongside it. Install `requirements-dev.txt`, then run:

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark_suite
```

The default run requires the local `experiments/quality_full/minigpt-medium_sft_checkpoint.pt` checkpoint and prepared TechQA splits. CPU quantization and CUDA precision timings identify their devices explicitly. Percentiles from 20 runs and in-process API load results describe this microbenchmark, not production network performance.

## Training infrastructure

[Phase 18 verification](evaluation/training_infrastructure_report.md) covers schedules, accumulation, mixed precision, exact fixed-order checkpoint resumption, early stopping, experiment manifests and CPU/CUDA profiling. Run YAML-configured training plus automatic profiling with:

```powershell
.\.venv\Scripts\python.exe -m training.run_experiments configs/training_experiments.yaml
```

Choose a new experiment name/output directory for each run. In SFT YAML, set `early_stopping_patience` and `early_stopping_min_delta` to enable early stopping; the best training checkpoint and final checkpoint are saved separately. Detailed profile traces remain under ignored `experiments/`; summaries and validation evidence are tracked under `evaluation/results/training_infrastructure/`.

## Production API and deployment

See the [production feature report](evaluation/production_readiness_report.md) for supported `/v1/completions` and `/v1/chat/completions` fields, Bearer authentication, per-key rate limits, health probes, Prometheus metrics, Docker, and CI/CD. Set `MINIGPT_API_KEYS` before exposing the service. `/v1/models` returns the model ID to use in completion requests.

```powershell
$env:MINIGPT_API_KEYS = "replace-with-your-own-random-key"
docker compose up --build -d
```

Compose requires the local checkpoint referenced in `compose.yaml`. The Docker image uses CPU PyTorch; raw model artifacts are mounted separately. The GitHub workflow runs tests and builds a GHCR image, publishing on main.

## Optional CUDA kernel experiments

[CUDA fundamentals and usage](docs/cuda_kernel_guide.md) cover the inference-only Triton RMSNorm, SwiGLU activation, and residual RMSNorm fusion. [Measured results](evaluation/results/cuda_kernels/report.md) compare 27 dtype/shape/operation cases against PyTorch eager and CUDA Graph replay. Small FP32 SwiGLU cases regressed; these are microbenchmarks, not end-to-end model speedups. Training retains PyTorch autograd.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-kernels.txt
.\.venv\Scripts\python.exe -m pytest evaluation/test_triton_kernels.py -q
.\.venv\Scripts\python.exe -m evaluation.benchmark_cuda_kernels
```

Kernels are opt-in through `enable_triton_inference(model)`. NVIDIA Nsight profiling remains pending installation of `nsys` or `ncu`; a capture runner and explicit status report are included.

## Technical v2 training with temperature monitoring

The [training goal and reproduction steps](docs/technical_training_goal.md) and
[measured results](evaluation/results/technical_v2/report.md) document a completed
technical continuation plus matched full-SFT/LoRA training cycle. New source-grouped
instruction splits contain 207 train / 15 validation / 20 test examples, with
Python and PostgreSQL documentation and short authored contexts.

The full-SFT best checkpoint is local at
`experiments/technical_v2_full/best_checkpoint.pt`. Held-out answer perplexity fell
from 97.86 to 20.02, but exact match remained zero and generated answers are still
unreliable. The overall lexical F1 increase is heavily influenced by refusal wording;
answerable-only F1 remains low. Treat the checkpoint as experimental.

Training used BF16, small batches, four CPU threads, a 100-ms batch delay, a GPU
allocation cap and temperature-triggered pause/stop controls. Sampled GPU temperature
was 39-48 C across this cycle; CPU temperature was not measured. Raw thermal samples,
configs, split/source hashes and per-example generations are saved with the report.

## Source-backed technical demo and v3 research model

The [v3 report](evaluation/results/technical_v3/report.md) records a validation-failure
review, 754 augmented training examples from 91 distinct facts, reduced refusal
frequency, fresh source-held-out evaluation and temperature-monitored training.
The checkpoint remains experimental: fresh answerable exact match was zero.

The playground's **Use source-backed technical catalog** option returns concise
authored answers and official documentation links from a finite 91-fact catalog.
Unsupported questions get an explicit catalog miss. Uncheck it to inspect raw
model generation. These lookup answers are separate from model accuracy.
Native `/generate`, `/chat` and `/generate/stream` requests enable it with
`use_technical_retrieval: true`; `/model` reports availability. The catalog ships
with Docker, and `MINIGPT_TECHNICAL_CATALOG` can override its path.

The prepared v3 Hub package uses custom MiniGPT safetensors and includes its
limitations in the [research model card](docs/technical_v3_model_card.md).

Published research weights: [Hugging Face technical-v3](https://huggingface.co/Dhanushkumaramk/minigpt-techqa/tree/main/technical-v3). The [upload receipt](evaluation/results/technical_v3/huggingface_upload.json) records the commit and successful remote SHA256 check. Use the custom loading steps in the release model card.
