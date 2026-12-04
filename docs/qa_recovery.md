# QA recovery with Wikipedia replay

This experiment starts from the 21M Wikipedia checkpoint and fine-tunes direct
answers while replaying training-only Wikipedia text. It addresses the forgetting
documented in the [training diagnosis](../evaluation/results/training_diagnosis/report.md).
The separately requested next 10M raw-text stage continues the Wikipedia branch
from 21M to 31M, preserving this QA branch rather than overwriting it again.

```mermaid
flowchart TD
    W21[Raw Wikipedia foundation: 21M targets] --> Q8[QA pilot: replay every 8 batches]
    W21 --> Q4[QA pilot: replay every 4 batches]
    Q8 --> V[Validation selects replay every 4]
    Q4 --> V
    W21 --> W31[Add exactly 10M new raw targets: 31M foundation]
    W31 --> F[Four QA epochs with the frozen replay recipe]
    V --> F
    V --> S[Compare QA branches by validation only]
    F --> S
    S --> P[Experimental local playground]
```

## Data

The prepared training set contains 7,381 records:

| Source | Training records | Task and limitations |
|---|---:|---|
| AI2 ARC | 3,211 | Human-authored science multiple-choice questions; options remain in the prompt, target is the complete correct option text. This is separate from open technical QA. |
| Databricks Dolly | 2,583 | Short open/general QA with empty context; human answers can contain errors. One known incorrect SQL example was excluded. |
| OpenAssistant | 462 | English root-level questions with reviewed rank-zero responses; review is not an expert correctness guarantee. |
| Existing authored seeds | 1,125 | Includes paraphrases/repetitions, 92 new technical facts, 91 existing catalog facts and five weighted conversational intents. These are not 1,125 independent facts. |

All full prompts/answers fit 256 tokens; no answers are silently truncated. The
sources are pinned by revision. ARC keeps its official source partitions; OASST
keeps root conversation groups and divides its official validation roots into
development/test; Dolly uses a normalized-question hash split. Exact question
families are protected before training, and authored seen-fact diagnostics stay
explicitly labelled. Related paraphrases across unrelated public sources and
global semantic/pretraining overlap are not fully audited.

The available prepared validation/test pools contain 1,092/3,564 examples. Small
stratified subsets are frozen for this bounded experiment. Answers with more than
96 tokens are excluded from free-generation scoring rather than compared against
truncated references. Conditional science-choice ranking and free generation are
reported as different metrics.

Source cards and terms:

- [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc): CC BY-SA 4.0.
- [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1): Apache 2.0.
- [Databricks Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k): CC BY-SA 3.0.
- Existing authored/catalog provenance remains in [DATA_SOURCES.md](../DATA_SOURCES.md).

Raw source messages, user IDs and training text remain local and ignored by Git.
Only selection metadata, diagnostic examples and aggregate evidence are exported.
No new weight release or blanket license grant is implied by this local training.

## Bounded training and selection

Two full-SFT candidates start independently from the same 21M checkpoint. Each
trains for four complete QA epochs at batch four, accumulation four, BF16, peak LR
1e-4 and cosine decay to 1e-6 after a 32-update warmup. One Wikipedia sequence of
256 targets is interleaved after every eight or every four QA batches. Actual QA
and replay target counts are logged; batch fraction and target-token fraction
are not the same. Prompt labels remain masked for QA; Wikipedia targets are all
supervised. Wikipedia replay comes only from the 21M **training** token stream.

Per-epoch checkpoints use QA validation loss plus a retention penalty beyond
1.5x baseline Wikipedia perplexity. Before looking at final test results, the two
best checkpoints are compared on frozen **free-running validation** questions.
Selection emphasizes public direct-QA overlap and penalizes repetition; a 2x
Wikipedia perplexity bound controls eligibility. These lexical measures are
limited, so the final report also includes actual outputs and a small semantic
review rather than claiming general technical accuracy from overlap alone.

Final test comparisons include the raw 21M model, the earlier narrow QA checkpoint
and the selected replay candidate. Known training prompts, public direct QA,
repeated authored held-out diagnostics and science questions remain separate groups.
The existing authored held-out concepts were evaluated previously and are repeated
diagnostics, not fresh untouched tests. Test data never selects training settings.

Four CPU threads, a 0.35 GPU process memory fraction and 100-ms batch pacing
constrain load. The guard pauses at 62 C, resumes at 52 C and stops at 72 C or
telemetry failure. Samples can miss peaks and CPU temperature is not measured.

## Reproduce

Run from the repository root with the existing tokenizer and checkpoints. Use fresh
directories for repeat experiments; scripts preserve existing completed runs.

```powershell
.\.venv\Scripts\python.exe -m data.download_qa_recovery
.\.venv\Scripts\python.exe -m data.prepare_qa_recovery
.\.venv\Scripts\python.exe -m pytest evaluation/test_qa_recovery.py -q
.\.venv\Scripts\python.exe -m training.qa_recovery
.\.venv\Scripts\python.exe -m evaluation.select_qa_recovery
.\.venv\Scripts\python.exe -m evaluation.evaluate_qa_recovery
```

The QA candidates remain under `experiments/qa_recovery/`, with source identity,
selection protocols and results under `evaluation/results/qa_recovery/`.

The completed pilot selected replay every four QA batches using validation only.
It recovered 12/13 known prompts, but public direct QA remained 0/28 exact and
all 20 manually reviewed public/authored outputs were incorrect or irrelevant.
See the [pilot report](../evaluation/results/qa_recovery/report.md) and
[actual generated answers](../evaluation/results/qa_recovery/benchmark.json).
Recovery of training examples does not establish generalization.

## Apply the frozen recipe after the raw 31M stage

The next raw-text continuation starts from the raw 21M model, not this QA branch.
After it completes, the validation-selected replay interval is applied to the
31M foundation in a separate directory. The QA dataset, four-epoch budget and
optimizer settings remain fixed; the earlier test results do not tune them.

```powershell
.\.venv\Scripts\python.exe -m training.qa_recovery --source experiments/wikitext_31m/minigpt-medium_wikipedia_31m.pt --output-dir experiments/qa_recovery_31m --results-dir evaluation/results/qa_recovery_31m --wiki-data data/processed/wikitext_31m --wikipedia-targets 31000000 --replay-every 4 --epochs 4
.\.venv\Scripts\python.exe -m evaluation.select_qa_recovery --experiment-dir experiments/qa_recovery_31m --output-dir evaluation/results/qa_recovery_31m
.\.venv\Scripts\python.exe -m evaluation.evaluate_qa_recovery --experiment-dir experiments/qa_recovery_31m --output-dir evaluation/results/qa_recovery_31m --baseline experiments/wikitext_31m/minigpt-medium_wikipedia_31m.pt --note "Repeated fixed diagnostics after the predeclared continuation and QA recipe; not a fresh untouched test."
```

The evaluator writes `semantic_review.json`. Read the generated/reference pairs
and fill each pending judgment and reason before exporting the report:

```powershell
.\.venv\Scripts\python.exe -m evaluation.report_qa_recovery --experiment-dir experiments/qa_recovery_31m --output-dir evaluation/results/qa_recovery_31m
```

The final diagnostic groups are repeated, not a new independent test. Both raw
Wikipedia target counts and separate QA/replay target counts are preserved.
Parameter count and vocabulary remain fixed throughout these runs.
