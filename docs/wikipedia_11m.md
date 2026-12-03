# Wikipedia continuation to 11 million cumulative tokens

This stage adds **5,000,000 new Wikipedia-derived training targets** to the previous
6M checkpoint, bringing this experiment chain to **11,000,000 targets**. It starts
from the prior model weights with a fresh optimizer and schedule, not from random
initialization or an exact optimizer-state resume.

The completed stage took **700.96 seconds (11 minutes 41 seconds)**, averaging
**7,133.0 targets/second**. Validation perplexity improved from **29.86 to 24.16**
and test perplexity from **31.13 to 25.20** on the same evaluation streams. GPU
samples ranged from **40 to 57 C** across evaluation and training. QA remained
**0/13 exact**, so the candidate was not deployed. See the
[measured report](../evaluation/results/wikitext_11m/report.md) and
[full run with per-probe outputs](../evaluation/results/wikitext_11m/run.json).

## Data boundaries

The sample contains 14,413 paragraphs from 713 articles. Both earlier selection
manifests are supplied to the preparation command: all **1,008 earlier training
article titles** and their normalized exact paragraph hashes are excluded. This
produces 1,721 distinct training article titles across the three-stage chain.
Repeated `--exclude-training-manifest` options record each ancestor manifest hash
and prevent a later stage from accidentally revisiting the first stage's articles.

The WikiText-103 raw revision, custom 8,192-token tokenizer and official source
partitions are unchanged. Validation and test streams are byte-identical to both
prior experiments, each with 32,768 targets; their selected articles/paragraphs
are excluded from training. These repeated diagnostics are not a new untouched
benchmark or evidence of broad factual QA accuracy. Historical pretraining overlap
is not audited, and buffer-shuffled selection is not uniform Wikipedia sampling.

The stream stores 5,000,001 uint16 IDs, yielding exactly 5,000,000 next-token
targets including boundary tokens. Short final windows and incomplete accumulation
groups are retained. Earlier checkpoints and the playground's working QA checkpoint
remain separate. More raw text is not a replacement for question-answer tuning.

## Reproduce

Run from the repository root after the 1M and first additional-5M stages. Use fresh
output directory names for repeats rather than overwriting recorded experiments.

```powershell
.\.venv\Scripts\python.exe -m data.prepare_wikitext_pilot --output-dir data/processed/wikitext_11m --train-tokens 5000000 --revision b08601e04326c79dfdd32d625aee71d232d685c3 --exclude-training-manifest data/processed/wikitext_1m/manifest.json --exclude-training-manifest data/processed/wikitext_5m/manifest.json
.\.venv\Scripts\python.exe -m pytest evaluation/test_wikitext_pilot.py -q
.\.venv\Scripts\python.exe -m training.wikitext_pilot --dataset data/processed/wikitext_11m --target-tokens 5000000 --initialize-from experiments/wikitext_5m/minigpt-medium_wikipedia_5m.pt --training-config configs/wikitext_5m.yaml --output-dir experiments/wikitext_11m --checkpoint-name minigpt-medium_wikipedia_11m.pt
.\.venv\Scripts\python.exe -m evaluation.report_wikitext_pilot --dataset data/processed/wikitext_11m --experiment-dir experiments/wikitext_11m --output-dir evaluation/results/wikitext_11m --guide wikipedia_11m.md
```

The [same 5M configuration](../configs/wikitext_5m.yaml) uses CUDA BF16, batch four,
accumulation four, context 256, seed 107, 64-update warmup, peak LR 3e-5 and cosine
decay to 3e-6. Four CPU threads, GPU process memory fraction 0.35 and 100-ms pacing
constrain load. The thermal guard pauses at 62 C, resumes at 52 C and stops at
72 C or telemetry failure. Samples can miss peaks and CPU temperature is not measured.

The output is `experiments/wikitext_11m/minigpt-medium_wikipedia_11m.pt`, whose
metadata records 5M targets for this stage and 11M cumulative Wikipedia targets.
The frozen serving gate requires improved Wikipedia validation loss and all 13
trained QA regression probes correct. No checkpoint is automatically deployed.
Source terms and baseline methodology are in the [1M guide](wikipedia_pilot.md).

## Playground setup

After the training evaluation, the 11M candidate was explicitly selected for local
playground use. This is a manual choice to inspect the model, not approval by the
quality gate. Its QA score remains 0/13 and sampled greedy completions repeat words;
the new [streaming receipt](../evaluation/results/wikitext_11m/playground_smoke.json)
records actual outputs rather than asserting factual correctness. Earlier weights
are preserved and the QA backend can remain available on port 8001.

The local playground uses port **8002** for this checkpoint. To start it after
the current backend has stopped:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_wikipedia_backend.ps1
```

Set this line in `frontend/.env.local` (the local file is ignored by Git):

```dotenv
MINIGPT_API_TARGET=http://127.0.0.1:8002
```

Then run `npm run dev` from `frontend/` and open Vite's address, normally
`http://127.0.0.1:5173`. Refresh an existing browser tab so model metadata reloads.
The playground displays **11M Wikipedia training tokens** and automatically selects
**text completion** for this checkpoint. Try `A computer is` as a passage beginning.
Completion mode supplies BOS without the chat markers the raw-text stage did not
train on. An explicit Chat option remains available for inspecting that behavior.
Source-backed catalog lookup is separate and disabled by default.

To return to the QA backend, point `MINIGPT_API_TARGET` back to
`http://127.0.0.1:8001` and refresh. Input format Auto will select chat for that model.

Prompt-format checks and a production build can be run with:

```powershell
cd frontend
node --experimental-strip-types --test tests/generation.test.mjs
npm run build
```
