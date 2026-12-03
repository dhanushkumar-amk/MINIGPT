# 5,000,000-token Wikipedia continuation

**Completed exactly 5,000,000 additional supervised next-token training positions in one pass.**
This is Wikipedia-text continuation of the existing custom MiniGPT, not a new model trained from scratch and not question-answer fine-tuning.

## Data and protocol

Source: [Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext), `wikitext-103-raw-v1`, pinned revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
Training selects 14,413 paragraphs from 713 articles. It is a sample of Wikipedia-derived text, not all of Wikipedia.
Each evaluation partition has 32,768 scored target tokens from its official source split. Selected held-out article titles and normalized exact paragraph hashes are excluded from training.
The existing 8,192-token tokenizer is retained. The stream stores 5,000,001 IDs (10,000,002 bytes as uint16), yielding exactly 5,000,000 shifted targets, including boundary tokens. The final short window is trained rather than dropped.
Historical pretraining overlap is not audited. The same fixed validation and test samples are scored before and after; test results do not tune the run.
Starting weights: `experiments/wikitext_5m/minigpt-medium_wikipedia_5m.pt`. Fresh optimizer and schedule; this is weight initialization, not exact resumption.
Cumulative Wikipedia targets in this lineage: 11,000,000.
Earlier training articles excluded from this stage: 1008.

## Measured training

| Measurement | Result |
|---|---:|
| Target tokens | 5,000,000 |
| Optimizer updates | 1221 |
| Training duration | 700.96 s |
| Training throughput | 7,133.0 targets/s |
| Peak allocated GPU tensor memory | 501.34 MiB |

Training duration includes the batch pacing, thermal checks, data loading within the loop and periodic checkpoint saves. It excludes corpus preparation, before/after evaluation and the final checkpoint export. Memory is the PyTorch allocated-tensor peak during training, not total device usage.
GPU: NVIDIA GeForce RTX 3050. Settings: BF16 mixed precision, batch four, accumulation four, context 256, four CPU threads, peak LR 3e-5, 64-update warmup and cosine decay to 3e-6.

## Before/after evaluation

| Partition | Before loss | After loss | Before perplexity | After perplexity |
|---|---:|---:|---:|---:|
| validation | 3.3967 | 3.1847 | 29.86 | 24.16 |
| test | 3.4381 | 3.2267 | 31.13 | 25.20 |

Trained technical/greeting regression probes: 0/13 exact before; 0/13 after. These are known training prompts, not held-out technical accuracy.
Lower encyclopedia-text perplexity does not prove factual QA ability. Raw-text continuation can reduce conversational instruction-following, so these probes are kept separate from language-model scores.

## Checkpoints and temperature

Candidate: `experiments\wikitext_11m\minigpt-medium_wikipedia_11m.pt` (local, ignored by Git). Its SHA256 is recorded in [run.json](run.json).
Source checkpoint unchanged: **True**. Serving checkpoint automatically changed: **False**.
Eligible under the predeclared validation/QA preservation rule: **False**.
The existing playground checkpoint is preserved. The pilot does not automatically replace a running API model.

GPU temperature samples across preparation-independent evaluation/training stages: 40-57 C over 344 readings. The guard pauses at 62 C, resumes at 52 C and stops at 72 C or telemetry failure. Samples may miss peaks; CPU temperature is not measured.

## Reproducibility

- [Full run and per-probe outputs](run.json)
- [Data selection, source revision and stream hashes](data_manifest.json)
- [Frozen protocol](protocol.json)
- [Temperature samples](thermal_samples.csv)
- [Commands and methodology](../../../docs/wikipedia_11m.md)
