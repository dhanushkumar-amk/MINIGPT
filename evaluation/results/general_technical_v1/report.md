# Direct-answer technical training results

This is a local full-SFT follow-up to v3, not a replacement for the published Hub release.
The model generates answers directly from a chat question; no reference passage or catalog lookup supplies these results.

## Training

Completed 8 bounded epochs in this phase; best validation checkpoint: epoch 7.
Starting checkpoint: `experiments/technical_v3_full/best_checkpoint.pt`.
Training uses 1,125 records with paraphrases and explicit conversation repetitions, not 1,125 independent facts.
The validation set is mostly paraphrases of training facts; its loss is not a broad generalization score.

| Epoch | Training loss | Validation loss |
|---:|---:|---:|
| 1 | 2.7193 | 2.2625 |
| 2 | 1.4621 | 1.3766 |
| 3 | 0.8132 | 0.8346 |
| 4 | 0.4138 | 0.5893 |
| 5 | 0.2013 | 0.4173 |
| 6 | 0.1013 | 0.3615 |
| 7 | 0.0583 | 0.3249 |
| 8 | 0.0449 | 0.3214 |

Sampled GPU temperature: 50-60 C over 277 readings. CPU temperature is not measured; samples may miss peaks.

## Before/after diagnostics

Decoding is fixed to greedy generation for both checkpoints. Exact match is text agreement; F1 is lexical overlap, not expert semantic grading.
Trained prompts and seen-concept paraphrases assess learned behavior, not unseen knowledge. Only eight new concepts are held out by this new dataset, and historical pretraining may contain related knowledge.

| Group | Examples | v3 exact match | New exact match | v3 F1 | New F1 |
|---|---:|---:|---:|---:|---:|
| trained prompt checks | 13 | 0.0% | 92.3% | 0.078 | 0.989 |
| heldout unseen concepts | 8 | 0.0% | 0.0% | 0.074 | 0.158 |
| heldout seen concept paraphrases | 12 | 0.0% | 41.7% | 0.090 | 0.696 |
| heldout seen intent paraphrases | 5 | 0.0% | 20.0% | 0.010 | 0.267 |



## Actual generated samples

These are trained-prompt smoke checks, not held-out successes.

**hi**

Hello! How can I help you with a technical question?

**hello**

Hello! How can I help you with a technical question?

**What is Python?**

Python is a high-level programming language used for scripting, automation, web development and data an applicational algoral computation.

**What is SQL?**

SQL is a language for querying and managing relational databases.

**What is an API?**

An API is an interface that lets software components communicate.

**What is Git?**

Git is a distributed version control system for tracking changes to files.

**What is Docker?**

Docker is a platform for building and running applications in containers.

**What is RAM?**

RAM is volatile working memory used by running programs.

**What is machine learning?**

Machine learning trains models to learn patterns from data and make predictions.

**What is a database?**

A database is an organized collection of data that can be stored, queried and updated.

**What is HTTP?**

HTTP is a protocol for exchanging requests and responses between clients and servers.

**What is JSON?**

JSON is a text format for exchanging structured data using objects, arrays and simple values.

**How do I parse a JSON string in Python?**

Use json.loads() to parse a JSON string.

## Artifacts and interpretation

- [Full per-example benchmark](benchmark.json) and [frozen evaluation protocol](protocol.json).
- [Training record](training_run.json), [data manifest](data_manifest.json) and [temperature samples](thermal_samples.csv).
- [Training and local startup guide](../../../docs/general_technical_training.md).

The checkpoint remains a small, narrow educational model. Reproducing trained answers does not establish reliable answers to arbitrary technical questions. No general assistant capability or production accuracy is claimed.
The previous technical-v3 evaluation and published weights are preserved separately.
