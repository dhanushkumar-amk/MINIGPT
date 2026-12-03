# One-million-token Wikipedia pilot

**Completed exactly 1,000,000 supervised next-token training positions in one pass.**
This is Wikipedia-text continuation of the existing custom MiniGPT, not a new model trained from scratch and not question-answer fine-tuning.

## Data and protocol

Source: [Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext), `wikitext-103-raw-v1`, pinned revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
Training selects 2,867 paragraphs from 265 articles. It is a sample of Wikipedia-derived text, not all of Wikipedia.
Each evaluation partition has 32,768 scored target tokens from its official source split. Selected held-out article titles and normalized exact paragraph hashes are excluded from training.
The existing 8,192-token tokenizer is retained. The stream stores 1,000,001 IDs (2,000,002 bytes as uint16), yielding exactly 1,000,000 shifted targets, including boundary tokens. The final short window is trained rather than dropped.
Historical pretraining overlap is not audited. The same fixed validation and test samples are scored before and after; test results do not tune the run.
Starting weights: `experiments/general_technical_refined/best_checkpoint.pt`. Fresh optimizer and schedule; this is weight initialization, not exact resumption.

## Measured training

| Measurement | Result |
|---|---:|
| Target tokens | 1,000,000 |
| Optimizer updates | 245 |
| Training duration | 138.09 s |
| Training throughput | 7,241.4 targets/s |
| Peak allocated GPU tensor memory | 501.34 MiB |

Training duration includes the batch pacing, thermal checks, data loading within the loop and periodic checkpoint saves. It excludes corpus preparation, before/after evaluation and the final checkpoint export. Memory is the PyTorch allocated-tensor peak during training, not total device usage.
GPU: NVIDIA GeForce RTX 3050. Settings: BF16 mixed precision, batch four, accumulation four, context 256, four CPU threads, peak LR 3e-5, 16-update warmup and cosine decay to 3e-6.

## Before/after evaluation

| Partition | Before loss | After loss | Before perplexity | After perplexity |
|---|---:|---:|---:|---:|
| validation | 7.2378 | 3.9425 | 1391.03 | 51.55 |
| test | 7.2845 | 3.9852 | 1457.54 | 53.79 |

Trained technical/greeting regression probes: 13/13 exact before; 0/13 after. These are known training prompts, not held-out technical accuracy.
Lower encyclopedia-text perplexity does not prove factual QA ability. Raw-text continuation can reduce conversational instruction-following, so these probes are kept separate from language-model scores.

## Checkpoints and temperature

Candidate: `experiments\wikitext_1m\minigpt-medium_wikipedia_1m.pt` (local, ignored by Git). Its SHA256 is recorded in [run.json](run.json).
Source checkpoint unchanged: **True**. Serving checkpoint automatically changed: **False**.
Eligible under the predeclared validation/QA preservation rule: **False**.
The existing playground checkpoint is preserved. The pilot does not automatically replace a running API model.

GPU temperature samples across preparation-independent evaluation/training stages: 51-56 C over 78 readings. The guard pauses at 62 C, resumes at 52 C and stops at 72 C or telemetry failure. Samples may miss peaks; CPU temperature is not measured.

## Reproducibility

- [Full run and per-probe outputs](run.json)
- [Data selection, source revision and stream hashes](data_manifest.json)
- [Frozen protocol](protocol.json)
- [Temperature samples](thermal_samples.csv)
- [Commands and methodology](../../../docs/wikipedia_pilot.md)
