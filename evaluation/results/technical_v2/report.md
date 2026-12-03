# Technical v2 training run

Date: 2026-12-03. RTX 3050; medium 13.9M-parameter model; seed 42.

## Dataset and protocol

Twenty primary documentation source pages were assigned to disjoint training/validation/test groups before expanding authored Q&A. Instruction splits: 207 training, 15 validation, 20 test. Twelve test examples are answerable and eight ask for unavailable information. Training supplements the authored examples with 64 short legacy TechQA training examples. Continued pretraining uses 173 documents: 13 new source pages, 32 legacy technical training documents and 128 TinyStories replay documents. Source terms and hashes are in data_manifest.json; raw HTML and checkpoints remain local.

The new QA data is synthetic and small, not independently expert-annotated. Prompts contain short authored documentation. Source-page separation reduces direct document overlap but does not establish independent topic/general-knowledge coverage. Refusal questions have shared generic forms across source groups. New authored examples fit the context without truncation.

## Training and resource use

| Stage | Budget | Last validation loss | Peak PyTorch allocation MiB | Sampled GPU temperature C |
|---|---|---:|---:|---|
| continuation | 512 microbatches / 64 updates | 4.6424 | 320.78 | 39-44 |
| full | 6 epochs / 156 updates | 2.7935 | 312.08 | 43-48 |
| lora | 6 epochs / 156 updates | 4.1977 | 146.27 | 43-48 |

Continuation initialized from the earlier quality_full checkpoint and trained 131,072 next-token targets. Both SFT methods initialized from that new continuation checkpoint and used six epochs, batch one, accumulation eight, BF16, LR 3e-5 to 1e-6, and warmup eight. Full SFT trained 13,891,584 parameters; rank-eight/alpha-sixteen LoRA trained 110,592. A shared learning rate is a controlled comparison, not independently optimized LoRA tuning. Validation snapshots use a 0.01 minimum-improvement threshold: full epoch six and LoRA epoch five. LoRA epoch six improved loss by less than that threshold and did not replace its best snapshot.

The thermal guard polls NVIDIA temperature about every two seconds, pauses at 62 C until <=52 C, and stops at 72 C or on telemetry errors. Each training/evaluation batch is paced by 100 ms; CPU threads are limited to four and PyTorch allocation to 35% of GPU memory. Observations are sampled, not guaranteed absolute peaks. CPU temperature and other components are not measured. Paced throughput must not be treated as an unrestricted performance benchmark.

## Held-out answer generation

Each model selects between greedy and a fixed sampling candidate using validation overlap F1 minus repeated-trigram rate. The selected setting is applied once to the full test split. Generation is capped at 48 tokens. Exact match normalizes whitespace/case only. Answer loss masks prompt targets. Lexical overlap is a proxy; generated commands are not executed.

| Model | Test answer loss | Test perplexity | Answerable exact match | Exact refusal | Answerable F1 | Overall F1 | Repeated trigram rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| before | 4.5836 | 97.86 | 0.000 | 0.000 | 0.038 | 0.096 | 0.000 |
| continued | 4.6512 | 104.71 | 0.000 | 0.000 | 0.062 | 0.082 | 0.000 |
| full | 2.9965 | 20.02 | 0.000 | 0.000 | 0.080 | 0.396 | 0.012 |
| lora | 4.3925 | 80.84 | 0.000 | 0.000 | 0.000 | 0.044 | 0.000 |

Validation-selected candidate: **full**. This selection uses only validation metrics and is not a production-readiness determination. Read per-example generations in benchmark.json before interpreting changes as useful answer correctness.

Manual inspection found malformed method names, incomplete words, and refusals on answerable questions. All 12 answerable test responses failed exact match. The overall F1 increase is substantially driven by near-template refusal wording: answerable-only F1 remains low. This run improves token prediction but does not meet the useful technical-answer goal. Do not promote it as a reliable assistant.

## Held-out documentation language modeling

| Model | Validation document perplexity | Test document perplexity |
|---|---:|---:|
| before | 135.04 | 192.93 |
| continued | 103.62 | 134.49 |

Document perplexity scores full held-out source pages and is different from answer-only perplexity. Lower teacher-forced loss does not establish reliable generated technical answers.

## Local checkpoints

- Continued base: `experiments/technical_v2_continuation/minigpt-medium_checkpoint.pt`
- Full SFT best: `experiments/technical_v2_full/best_checkpoint.pt`
- LoRA best training snapshot: `experiments/technical_v2_lora/best_checkpoint.pt`
- Final standalone adapter: `experiments/technical_v2_lora/minigpt-medium_lora_adapter.pt`

The LoRA best snapshot contains wrapped adapter layers; use the evaluator loading path or merge into the shared base before serving. Existing API defaults and previously prepared Hub release artifacts are unchanged. See [goal and reproduction](../../../docs/technical_training_goal.md).
