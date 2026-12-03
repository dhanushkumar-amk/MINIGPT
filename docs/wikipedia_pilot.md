# Wikipedia: exact one-million-token pilot

This experiment continues the custom 13.9M MiniGPT using **1,000,000 Wikipedia-derived
next-token targets**, then measures language-model loss and conversational regression.
It does not promise a perfect model or reliable answers to arbitrary questions.
See the [measured report](../evaluation/results/wikitext_1m/report.md).

## Data

The source is [WikiText-103 raw](https://huggingface.co/datasets/Salesforce/wikitext),
a Wikipedia-derived language-model corpus. The preparation script pins the dataset
revision and streams a bounded sample rather than requiring all of Wikipedia.
It recognizes article headings before shuffling paragraphs, removes empty/short
lines and section headings, normalizes NFC/whitespace and restores WikiText's
`@-@`, `@,@` and `@.@` punctuation markers. A seeded 4,096-paragraph shuffle buffer
provides a reproducible sample; it is not a uniform sample of all Wikipedia.

Official train/validation/test source partitions are retained. Selected evaluation
article titles and exact normalized paragraphs are protected before training data
selection. Validation and test each contain 32,768 targets. This does not establish
absence of semantic overlap with older checkpoints' entire training histories.

The training stream contains 1,000,001 uint16 IDs, about 2 MB, including document
boundary tokens. Every shifted target is trained once. A context-256 dataset has
3,907 windows, with a 64-target final window; padding labels are ignored. This
avoids rounding the million-token budget down to a multiple of 256.

The source dataset advertises CC BY-SA 3.0 and GFDL tags. Keep its attribution and
consult the [source card](https://huggingface.co/datasets/Salesforce/wikitext) for
terms before redistributing source text or derived releases. Raw text and token
streams remain local and ignored by Git; the tracked manifest contains source
revision, row indices, article titles and hashes.

## Run

The existing tokenizer and refined direct-answer checkpoint must be available.
Run from the repository root. Choose fresh output directories for repeats; do not
overwrite the recorded pilot. To reproduce the measured data exactly, pass the
revision from its manifest using `--revision`.

```powershell
.\.venv\Scripts\python.exe -m data.prepare_wikitext_pilot
.\.venv\Scripts\python.exe -m pytest evaluation/test_wikitext_pilot.py -q
.\.venv\Scripts\python.exe -m training.wikitext_pilot
.\.venv\Scripts\python.exe -m evaluation.report_wikitext_pilot
```

The [configuration](../configs/wikitext_1m.yaml) uses batch four, accumulation four,
BF16, peak LR 3e-5 and 16 optimizer-update warmup steps followed by cosine decay.
The quota applies only to this Wikipedia continuation, not historical training or
evaluation tokens. No QA examples are mixed into the million-token quota.

Four CPU threads, GPU process memory fraction 0.35 and 100-ms batch pacing constrain
resource use. The GPU thermal guard pauses at 62 C, resumes at 52 C and stops at
72 C or telemetry failure. It does not monitor CPU temperature or guarantee peak
temperatures between readings.

The source checkpoint is never overwritten. The candidate is saved under
`experiments/wikitext_1m/minigpt-medium_wikipedia_1m.pt`; periodic progress snapshots
also preserve weights and optimizer state. The runner requires a fresh output
directory and does not expose a resume command. Its progress snapshots are not a
claim that exact CLI resumption has been implemented for this new runner.

## Evaluate before serving

The same fixed Wikipedia validation/test samples are scored before and after.
Thirteen trained technical/greeting prompts check for catastrophic forgetting;
their exact-match rate is not unseen-question accuracy. Decoding is fixed to
greedy generation. Corpus preparation and before/after evaluation are excluded
from measured training time; pacing and mid-run checkpoint writes are included.

A frozen eligibility rule requires improved Wikipedia validation loss and retention
of every previously correct regression probe. The pilot does **not automatically
switch the running API**. If raw-text training damages chat behavior, keep the
existing served checkpoint and plan a separate QA fine-tuning stage before deployment.
