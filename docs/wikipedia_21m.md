# Wikipedia continuation to 21 million cumulative tokens

This stage adds **10,000,000 Wikipedia-derived training targets** to the previous
11M checkpoint, bringing this experiment chain to **21,000,000 targets**. It
continues the same custom 13.9M-parameter model and tokenizer with a fresh optimizer
and schedule. This is not a model trained from random initialization, an exact
optimizer-state resume, or evidence of reliable technical question answering.

The completed stage took **1,388.63 seconds (23 minutes 9 seconds)**, averaging
**7,201.3 targets/second**. Validation perplexity improved from **24.16 to 18.79**
and test perplexity from **25.20 to 19.64** on the fixed evaluation streams. GPU
samples ranged from **42 to 60 C** across evaluation/training. QA remained **0/13
exact**, so the candidate did not qualify for serving. See the
[measured report](../evaluation/results/wikitext_21m/report.md) and
[full run with per-probe outputs](../evaluation/results/wikitext_21m/run.json).

## Data and accounting

The new sample selects 28,241 paragraphs from 1,276 articles. All three earlier
training selection manifests are supplied for exclusion, protecting **1,721 prior
article titles** and their normalized paragraph hashes. The four-stage chain has
2,997 distinct selected training article titles. Selection is buffer-shuffled and
is not uniform across Wikipedia; selected articles are not necessarily read in full.

The WikiText-103 raw revision and 8,192-token tokenizer remain pinned. Validation
and test streams are byte-identical to earlier stages, each with 32,768 targets.
Their selected titles/paragraphs are excluded from training. These are repeated
diagnostics, not fresh untouched benchmarks; historical semantic overlap is not
audited. No test scores tune the learning rate or schedule.

The training stream stores 10,000,001 uint16 IDs (20,000,002 bytes) and yields exactly
10,000,000 shifted targets, including boundary tokens. There are 39,063 windows
at context 256, including a final 128-target window. Padding is ignored and the
last incomplete accumulation group is retained. The quota covers this stage only;
11M previous targets are recorded separately in checkpoint lineage metadata.

## Reproduce

Run from the repository root after completing the earlier stages. Preserve the
original data/runs and choose fresh output names for repeated experiments.

```powershell
.\.venv\Scripts\python.exe -m data.prepare_wikitext_pilot --output-dir data/processed/wikitext_21m --train-tokens 10000000 --revision b08601e04326c79dfdd32d625aee71d232d685c3 --exclude-training-manifest data/processed/wikitext_1m/manifest.json --exclude-training-manifest data/processed/wikitext_5m/manifest.json --exclude-training-manifest data/processed/wikitext_11m/manifest.json
.\.venv\Scripts\python.exe -m pytest evaluation/test_wikitext_pilot.py -q
.\.venv\Scripts\python.exe -m training.wikitext_pilot --dataset data/processed/wikitext_21m --target-tokens 10000000 --initialize-from experiments/wikitext_11m/minigpt-medium_wikipedia_11m.pt --training-config configs/wikitext_10m.yaml --output-dir experiments/wikitext_21m --checkpoint-name minigpt-medium_wikipedia_21m.pt
.\.venv\Scripts\python.exe -m evaluation.report_wikitext_pilot --dataset data/processed/wikitext_21m --experiment-dir experiments/wikitext_21m --output-dir evaluation/results/wikitext_21m --guide wikipedia_21m.md
```

The [10M configuration](../configs/wikitext_10m.yaml) uses CUDA BF16, batch four,
accumulation four, context 256, seed 107, a 128-update warmup, peak LR 3e-5 and cosine
decay to 3e-6. The longer warmup maintains approximately the same warmup fraction as
the previous 5M rounds. Four CPU threads, a 0.35 process memory fraction and 100-ms
batch pacing constrain load. The GPU guard pauses at 62 C, resumes at 52 C and stops
at 72 C or telemetry failure. Samples may miss peaks and CPU temperature is not measured.

The candidate is saved to `experiments/wikitext_21m/minigpt-medium_wikipedia_21m.pt`.
Progress snapshots are saved every 100 optimizer updates. The runner still requires
a fresh output directory and does not expose an exact-resume command. Earlier
checkpoints are preserved. The playground remains on its explicitly selected 11M
checkpoint; this run does not automatically switch it to the 21M candidate.

Wikipedia perplexity and the 13 previously trained technical/greeting regression
probes are measured separately. The frozen serving gate requires improved
Wikipedia validation loss and all 13 probes correct. Source terms and initial
methodology are documented in the [1M guide](wikipedia_pilot.md).
