# Wikipedia continuation to 31 million cumulative targets

This stage adds exactly **10,000,000 supervised Wikipedia-derived next-token
positions** to the raw 21M checkpoint. It uses the same 13,891,584 parameters,
8,192-token vocabulary and 256-token context. Training changes the weights,
not the number of parameters or vocabulary entries.

**Completed:** validation perplexity improved from **18.79 to 16.24** and test
perplexity from **19.64 to 17.18**. Known QA regression prompts remained **0/13
exact**. The raw checkpoint therefore failed the frozen QA-preservation serving
gate. See [the measured report](../evaluation/results/wikitext_31m/report.md).

Recorded training duration was **4,198.25 seconds (69 minutes 58 seconds)** and
elapsed-time throughput was **2,381.9 targets/second**, including an
application-requested Windows sleep. The System log records sleep at 16:01:58
and resume at 16:48:49 on December 4, 2026 (Asia/Calcutta). The training process
resumed without restarting. The largest training temperature-sample gap was
2,810.83 seconds; GPU samples outside the gap ranged from **35 to 58 C** across
training/evaluation. These are sampled temperatures, not a measured continuous
maximum. The interruption remains in the timings rather than being removed.

The source is WikiText-103 raw, a Wikipedia-derived corpus, pinned at revision
`b08601e04326c79dfdd32d625aee71d232d685c3`. This is not all of Wikipedia.
The prepared sample contains **28,832 paragraphs from 1,237 articles**. All
2,997 article titles selected in the previous four stages and their paragraph
hashes are excluded. The five-stage chain contains 4,234 distinct selected
article titles; articles are not necessarily consumed in full.

Validation/test streams are byte-identical to the preceding stages, each with
32,768 scored targets. Their selected titles/hashes are also excluded from
training. Historical semantic overlap is not audited. These are repeated
diagnostics and do not tune this continuation.

The training file stores 10,000,001 uint16 IDs (20,000,002 bytes), yielding
exactly 10,000,000 shifted targets including boundary tokens. The final short
window and incomplete accumulation group are retained. QA fine-tuning/replay
targets are recorded separately and do not inflate the requested raw-text quota.

## Reproduce

Run from the repository root after completing the 21M stage. Use fresh output
directories for repeats; existing evidence and checkpoints are preserved.

```powershell
.\.venv\Scripts\python.exe -m data.prepare_wikitext_pilot --output-dir data/processed/wikitext_31m --train-tokens 10000000 --revision b08601e04326c79dfdd32d625aee71d232d685c3 --exclude-training-manifest data/processed/wikitext_1m/manifest.json --exclude-training-manifest data/processed/wikitext_5m/manifest.json --exclude-training-manifest data/processed/wikitext_11m/manifest.json --exclude-training-manifest data/processed/wikitext_21m/manifest.json
.\.venv\Scripts\python.exe -m training.wikitext_pilot --dataset data/processed/wikitext_31m --target-tokens 10000000 --initialize-from experiments/wikitext_21m/minigpt-medium_wikipedia_21m.pt --training-config configs/wikitext_10m.yaml --output-dir experiments/wikitext_31m --checkpoint-name minigpt-medium_wikipedia_31m.pt
.\.venv\Scripts\python.exe -m evaluation.report_wikitext_pilot --dataset data/processed/wikitext_31m --experiment-dir experiments/wikitext_31m --output-dir evaluation/results/wikitext_31m --guide wikipedia_31m.md
```

Settings remain BF16, batch four, accumulation four, peak LR 3e-5, 128-update
warmup, cosine decay to 3e-6, seed 107 and weight decay 0.1. This is initialization
from the preceding weights with a fresh optimizer, not exact optimizer resumption.
Four CPU threads, a 0.35 GPU process-memory fraction and 100-ms batch pacing
constrain load. The thermal guard pauses at 62 C, resumes at 52 C and stops at
72 C or telemetry failure. Temperature samples can miss peaks; CPU temperature
is not measured.

The raw checkpoint stays separate from the [QA-recovery branch](qa_recovery.md).
After this continuation, the previously validation-selected QA/replay recipe is
applied to the 31M foundation. The raw checkpoint alone is not evidence of
conversational ability and does not automatically replace a running API model.

Source terms and attribution are recorded in [DATA_SOURCES.md](../DATA_SOURCES.md).
Weights and raw training text remain local and ignored by Git.
