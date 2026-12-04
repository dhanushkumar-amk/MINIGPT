# 10,000,000-token Wikipedia continuation

**Completed exactly 10,000,000 additional supervised next-token training positions in one pass.**
This is Wikipedia-text continuation of the existing custom MiniGPT, not a new model trained from scratch and not question-answer fine-tuning.

## Data and protocol

Source: [Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext), `wikitext-103-raw-v1`, pinned revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
Training selects 28,832 paragraphs from 1237 articles. It is a sample of Wikipedia-derived text, not all of Wikipedia.
Each evaluation partition has 32,768 scored target tokens from its official source split. Selected held-out article titles and normalized exact paragraph hashes are excluded from training.
The existing 8,192-token tokenizer is retained. The stream stores 10,000,001 IDs (20,000,002 bytes as uint16), yielding exactly 10,000,000 shifted targets, including boundary tokens. The final short window is trained rather than dropped.
Historical pretraining overlap is not audited. The same fixed validation and test samples are scored before and after; test results do not tune the run.
Starting weights: `experiments/wikitext_21m/minigpt-medium_wikipedia_21m.pt`. Fresh optimizer and schedule; this is weight initialization, not exact resumption.
Cumulative Wikipedia targets in this lineage: 31,000,000.
Earlier training articles excluded from this stage: 2997.

## Measured training

| Measurement | Result |
|---|---:|
| Target tokens | 10,000,000 |
| Optimizer updates | 2442 |
| Training duration | 4198.25 s |
| Training throughput | 2,381.9 targets/s |
| Peak allocated GPU tensor memory | 501.34 MiB |

Training duration includes the batch pacing, thermal checks, data loading within the loop and periodic checkpoint saves. It excludes corpus preparation, before/after evaluation and the final checkpoint export. Memory is the PyTorch allocated-tensor peak during training, not total device usage.
GPU: NVIDIA GeForce RTX 3050. Settings: BF16 mixed precision, batch four, accumulation four, context 256, four CPU threads, peak LR 3e-5, 128-update warmup and cosine decay to 3e-6.

## Before/after evaluation

| Partition | Before loss | After loss | Before perplexity | After perplexity |
|---|---:|---:|---:|---:|
| validation | 2.9335 | 2.7872 | 18.79 | 16.24 |
| test | 2.9777 | 2.8436 | 19.64 | 17.18 |

Trained technical/greeting regression probes: 0/13 exact before; 0/13 after. These are known training prompts, not held-out technical accuracy.
Lower encyclopedia-text perplexity does not prove factual QA ability. Raw-text continuation can reduce conversational instruction-following, so these probes are kept separate from language-model scores.

## Checkpoints and temperature

Candidate: `experiments\wikitext_31m\minigpt-medium_wikipedia_31m.pt` (local, ignored by Git). Its SHA256 is recorded in [run.json](run.json).
Source checkpoint unchanged: **True**. Serving checkpoint automatically changed: **False**.
Eligible under the predeclared validation/QA preservation rule: **False**.
The existing playground checkpoint is preserved. The pilot does not automatically replace a running API model.

### Recorded interruption

Windows System log records application-requested sleep at 2026-12-04 16:01:58 Asia/Calcutta and return from low power at 16:48:49. Training process resumed and continued the same run.
Elapsed training duration and throughput include this gap. Temperature samples do not cover the gap. Cause beyond the reported sleep reason is not established.
Largest thermal-reading gap in training: 2810.83 seconds.
[Recorded environment event](environment_events.json)

GPU temperature samples across preparation-independent evaluation/training stages: 35-58 C over 668 readings. The guard pauses at 62 C, resumes at 52 C and stops at 72 C or telemetry failure. Samples may miss peaks; CPU temperature is not measured.

## Reproducibility

- [Full run and per-probe outputs](run.json)
- [Data selection, source revision and stream hashes](data_manifest.json)
- [Frozen protocol](protocol.json)
- [Temperature samples](thermal_samples.csv)
- [Commands and methodology](../../../docs/wikipedia_31m.md)
