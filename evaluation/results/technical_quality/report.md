# Technical Quality Benchmark

Seed: 42. Test data was held out from decoding-setting and retrieval-threshold selection.
Device: cuda. Dataset sizes: 481 train, 60 validation, 61 test.

## Full fine-tuning vs LoRA

| Method | Trainable parameters | Validation loss | Best validation settings | Test overlap precision | Test repeated trigram rate | Test exact match |
|---|---:|---:|---|---:|---:|---:|
| full | 13891584 | 4.2619 | `{"temperature":0.5,"top_k":20,"top_p":0.85,"repetition_penalty":1.2}` | 0.2055 | 0.0000 | 0.0000 |
| lora | 110592 | 5.3479 | `{"temperature":0.5,"top_k":20,"top_p":0.85,"repetition_penalty":1.2}` | 0.0659 | 0.0000 | 0.0000 |

Overlap and repetition are automatic lexical proxies; exact match is very strict for open answers. Read the JSON per-example generations before treating these as answer-quality judgments.

## Decoding settings

Each method selected one setting on the validation split using overlap precision minus repeated-trigram rate. That setting was then evaluated once on test data.

| Method | Split | Temperature | Top-k | Top-p | Repetition penalty | Examples | Overlap precision | Repeated trigram rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| full | validation | 0.0 | None | 1.0 | 1.0 | 60 | 0.1502 | 0.4655 |
| full | validation | 0.7 | 40 | 0.9 | 1.1 | 60 | 0.0325 | 0.0000 |
| full | validation | 0.5 | 20 | 0.85 | 1.2 | 60 | 0.2359 | 0.0000 |
| full | validation | 0.8 | 40 | 0.95 | 1.2 | 60 | 0.0319 | 0.0000 |
| full | test | 0.5 | 20 | 0.85 | 1.2 | 61 | 0.2055 | 0.0000 |
| lora | validation | 0.0 | None | 1.0 | 1.0 | 60 | 0.0873 | 0.1125 |
| lora | validation | 0.7 | 40 | 0.9 | 1.1 | 60 | 0.0381 | 0.0000 |
| lora | validation | 0.5 | 20 | 0.85 | 1.2 | 60 | 0.0941 | 0.0000 |
| lora | validation | 0.8 | 40 | 0.95 | 1.2 | 60 | 0.0793 | 0.0000 |
| lora | test | 0.5 | 20 | 0.85 | 1.2 | 61 | 0.0659 | 0.0000 |

## Retrieval confidence

Validation selected minimum term coverage 0.30. On held-out TechQA positives, retrieval coverage was 0.7377 (45/61); mean retrieved answer overlap precision was 0.2884 across all queries and 0.3910 among accepted queries. Synthetic negative false accepts: 0/4.

The retrieval catalog contains only the TechQA training questions. Held-out queries use their original question wording. Retrieved answer overlap is a lexical proxy against the held-out reference, not a semantic correctness judgment. Four synthetic negatives are a small diagnostic, not a representative OOD test set. The retriever's term coverage is not a calibrated probability.

Detailed per-example generations, validation sweep, checkpoint references, and counts are in `benchmark.json`; tabular data are in `generation.csv` and `retrieval_thresholds.csv`.
