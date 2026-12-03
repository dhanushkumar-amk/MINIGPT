# Five million additional Wikipedia tokens

This stage continues the 1M-token Wikipedia checkpoint with **5,000,000 additional
supervised next-token positions**. The experiment chain therefore reaches
**6,000,000 Wikipedia training targets**, separate from older story and QA training.
It is not a new model trained from scratch or a claim that all Wikipedia is learned.

The completed stage took **695.32 seconds (11 minutes 35 seconds)**, averaging
**7,190.9 targets/second**. Validation perplexity improved from **51.55 to 29.86**
and test perplexity from **53.79 to 31.13** on the same fixed evaluation streams.
GPU samples across training/evaluation ranged from **51 to 61 C**. The trained QA
checks remained **0/13 exact**, so the candidate was not deployed. See the
[full report](../evaluation/results/wikitext_5m/report.md) and
[per-probe outputs](../evaluation/results/wikitext_5m/run.json).

## Data and evaluation

The same pinned WikiText-103 raw revision and existing 8,192-token tokenizer are
used. This stage selects 14,501 paragraphs from 743 articles. All 265 articles
selected for the earlier 1M training stage are excluded, as are their exact
normalized paragraph hashes. The new training stream contains 5,000,001 uint16
IDs (10,000,002 bytes) and retains the short final window, giving exactly 5,000,000
training targets in a single pass.

The validation and test streams are byte-identical to the 1M pilot: 32,768 targets
each from their official source partitions. Their selected article titles and
exact normalized paragraphs are excluded from training. These are repeated
diagnostic evaluations across stages, not new untouched test benchmarks. No test
scores select the learning rate or schedule. The paragraph-buffer sample is
reproducible, not a uniform random sample of all Wikipedia.

Wikipedia language-model loss and the 13 trained technical/greeting probes remain
separate measures. The 1M checkpoint already lost its trained QA behavior. More
raw text does not by itself restore conversational instruction-following. Serving
eligibility requires improved validation loss and **all 13 probes correct**, so an
already-broken zero-correct baseline cannot qualify merely by retaining zero.
The runner never automatically replaces the playground's working QA checkpoint.

## Reproduce

Run from the repository root after completing the 1M pilot. Use fresh output
directories for any repeats so the measured original remains preserved.

```powershell
.\.venv\Scripts\python.exe -m data.prepare_wikitext_pilot --output-dir data/processed/wikitext_5m --train-tokens 5000000 --revision b08601e04326c79dfdd32d625aee71d232d685c3 --exclude-training-manifest data/processed/wikitext_1m/manifest.json
.\.venv\Scripts\python.exe -m pytest evaluation/test_wikitext_pilot.py -q
.\.venv\Scripts\python.exe -m training.wikitext_pilot --dataset data/processed/wikitext_5m --target-tokens 5000000 --initialize-from experiments/wikitext_1m/minigpt-medium_wikipedia_1m.pt --training-config configs/wikitext_5m.yaml --output-dir experiments/wikitext_5m
.\.venv\Scripts\python.exe -m evaluation.report_wikitext_pilot --dataset data/processed/wikitext_5m --experiment-dir experiments/wikitext_5m --output-dir evaluation/results/wikitext_5m
```

The [configuration](../configs/wikitext_5m.yaml) keeps batch four, accumulation four,
BF16, context 256, peak LR 3e-5, minimum LR 3e-6 and four CPU threads. Warmup lasts
64 optimizer updates, followed by cosine decay. This initializes model weights
from the prior stage with a fresh optimizer and schedule; it is not exact optimizer
resumption. A 0.35 GPU memory fraction and 100-ms batch pacing constrain load.
The GPU guard pauses at 62 C, resumes at 52 C and stops at 72 C or telemetry failure.
Readings can miss peaks and CPU temperature is not measured.

The candidate is saved locally as
`experiments/wikitext_5m/minigpt-medium_wikipedia_5m.pt`. Its metadata identifies
the 5M stage quota and 6M cumulative Wikipedia targets. The 1M checkpoint and current
served QA checkpoint are preserved. The [1M methodology](wikipedia_pilot.md)
describes preprocessing, source terms and token accounting in more detail.
