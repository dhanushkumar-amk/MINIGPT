# Technical Continued Pretraining Report

Date: 2026-12-02

## Data preparation

Source: NVIDIA [TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval), whose dataset card declares Apache-2.0. The source contains IBM technical support documentation; review the original content terms before redistribution, as recorded in `DATA_SOURCES.md`.

The preparation script extracts only documentation passages. It reserves documents associated with the QA validation and test splits, removes exact duplicate passages across splits, and adds a fixed-seed sample of 1,500 TinyStories documents to the training data as general-text replay. Seed: 42.

| Split or source | Documents | Token IDs |
|---|---:|---:|
| Technical training documents | 377 | 1,306,203 |
| TinyStories replay added to training | 1,500 | 541,598 |
| Combined training data | 1,877 | 1,847,801 |
| Technical validation documents | 43 | 152,492 |
| Held-out technical test documents | 60 | 131,381 |

TinyStories replay is 29.3% of training token IDs. Dataset counts and split details are saved locally in `data/processed/techqa_pretraining/statistics.json`.

## Continued-pretraining run

- Run: `20261202T083653Z-de4608887e`
- Initialization: `experiments/tinystories_medium_gpu_continuation/minigpt-medium_checkpoint.pt`, model weights only; optimizer and schedule initialized fresh.
- Model: 13.9M parameters, medium config, 256-token context.
- Device and precision: CUDA, BF16.
- Training: one pass, 1,805 microbatches, 226 optimizer updates, 3e-6 peak learning rate, gradient accumulation 8.
- Training time: 45.3 seconds.

## Held-out language-model metrics

Both checkpoints were evaluated with the same tokenizer, technical-document splits, and full-split token-weighted next-token loss.

| Split | Before loss | Before perplexity | After loss | After perplexity |
|---|---:|---:|---:|---:|
| Validation | 7.326 | 1,519.2 | 5.711 | 302.2 |
| Test | 7.430 | 1,685.8 | 5.822 | 337.7 |

Continued pretraining substantially improved next-token prediction on held-out technical documents.

## Held-out answer generation

The QA test set was not used to train the model or the technical-document language-model objective. Both checkpoints were evaluated on the same 61 prepared TechQA test prompts with greedy decoding, KV cache enabled, seed 42, and a 48-token generation limit.

| Metric | Before | After |
|---|---:|---:|
| Repeated-word ratio (lower is better) | 0.296 | 0.222 |
| Repeated-trigram rate (lower is better) | 0.127 | 0.136 |
| EOS stop rate | 44.3% | 1.6% |
| Reference-word overlap precision | 17.4% | 7.8% |
| Sentence punctuation rate | 90.2% | 50.8% |

The continued model repeated fewer individual words but did not answer technical questions more accurately, repeated some token sequences, and almost never stopped at EOS. It produced story-like completions and occasional character loops. This experiment improves technical-document language modeling, but does not yield a reliable technical QA model. Keep the current playground checkpoint and TechQA retrieval path; do not serve this continuation checkpoint as a successful assistant.

Full per-example local reports are in `experiments/technical_continuation/` and are ignored by Git. The aggregate results above are kept in this tracked report; the JSON and CSV artifacts can be regenerated with the commands in `README.md`.
