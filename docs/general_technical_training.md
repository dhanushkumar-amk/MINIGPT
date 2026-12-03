# Direct-answer technical training

This local follow-up trains the custom 13.9M MiniGPT on user questions followed
directly by assistant answers. It addresses the mismatch between the playground's
plain questions and v3's supplied-reference training. It does not replace the
published technical-v3 Hub weights or establish general assistant capability.

See the [completed run and before/after diagnostics](../evaluation/results/general_technical_v1/report.md)
for measured results, temperature samples and actual generated answers.
The [refinement report](../evaluation/results/general_technical_refined/report.md)
records the subsequent continuation prompted by a malformed trained Python answer.

The completed phases ran eight plus four bounded epochs. The selected refined
checkpoint matches 13/13 trained-prompt checks, 7/12 held-out phrasings of seen
facts and 2/5 held-out phrasings of seen conversational intents. It still matches
0/8 unseen-concept answers exactly. These are small lexical diagnostics, not
general technical accuracy. The [live API receipt](../evaluation/results/general_technical_refined/local_api_smoke.json)
records five correct trained-prompt responses streamed through the actual Vite
proxy with lookup disabled, including `hi` and the Python definition.

## Data and checks

The [seed file](../data/general_technical_seed.py) contains 104 authored technical
facts and five conversational intents. The [preparation script](../data/prepare_general_technical.py)
reserves eight new concepts for a small final test and four for validation.
Training uses 92 new facts, the existing 91 catalog facts, paraphrases and explicit
conversation weighting. Its 1,125 records include repetitions and do not represent
1,125 independent facts. Topics cover basic Python, SQL, web development,
networking, Git, containers, operating systems, hardware, machine learning and
security.

The 101 validation examples comprise 92 seen-concept paraphrases, five seen-intent
paraphrases and four unseen concepts. Selection by validation loss therefore
mostly measures reproduction of known facts in a different prompt. Final unseen
diagnostics are reported separately. Related concepts may already have appeared
in historical model training; no full semantic contamination audit is claimed.

Every complete prompt/answer fits 256 tokens. Prompt labels are masked during SFT.
The preparation tests verify held-out concepts, prompt separation, reproducibility
and that the SFT loader does not truncate answers. No reference passage, lookup
fallback or hardcoded API greeting supplies the model's generated answers.
Wikipedia/SQuAD and the downloaded Dolly candidate set are not used in this run.

## Reproduce the experiment

Run from the repository root with the existing custom tokenizer and v3 checkpoint.
Use fresh output names when repeating an experiment; keep the original data,
configuration and results to preserve comparisons.

```powershell
.\.venv\Scripts\python.exe -m data.prepare_general_technical
.\.venv\Scripts\python.exe -m pytest evaluation/test_general_technical_data.py -q
.\.venv\Scripts\python.exe -m training.sft data/processed/general_technical_v1/train.jsonl tokenizer/tokenizer.json experiments/technical_v3_full/best_checkpoint.pt --validation-dataset data/processed/general_technical_v1/validation.jsonl --model-config configs/medium.yaml --sft-config configs/general_technical_sft.yaml --output-dir experiments/general_technical_v1 --max-steps 512
.\.venv\Scripts\python.exe -m evaluation.evaluate_general_technical
```

The first phase completed eight bounded epochs and selected epoch seven under its
minimum-improvement rule. Trained-question checks improved from 0/13 to 12/13
exact matches, but the Python definition still ended in malformed text. That
training-example failure triggered a four-epoch, lower-LR continuation on the same
training data, with its own output directory and [configuration](../configs/general_technical_refine.yaml):

```powershell
.\.venv\Scripts\python.exe -m training.sft data/processed/general_technical_v1/train.jsonl tokenizer/tokenizer.json experiments/general_technical_v1/best_checkpoint.pt --validation-dataset data/processed/general_technical_v1/validation.jsonl --model-config configs/medium.yaml --sft-config configs/general_technical_refine.yaml --output-dir experiments/general_technical_refined --max-steps 563
.\.venv\Scripts\python.exe -m evaluation.evaluate_general_technical --candidate experiments/general_technical_refined/best_checkpoint.pt --output-dir evaluation/results/general_technical_refined --note "Repeated small diagnostics after continuation chosen from trained-prompt inspection; not a new untouched test benchmark."
.\.venv\Scripts\python.exe -m evaluation.report_general_technical --experiment-dir experiments/general_technical_refined --output-dir evaluation/results/general_technical_refined
```

This continuation is weight initialization with a fresh optimizer and schedule,
not exact resumption. The small diagnostic test is repeated, and must not be
presented as a new untouched test set. No test examples enter training.

The [training configuration](../configs/general_technical_sft.yaml) uses seed 103,
CUDA BF16, microbatch two, accumulation four, AdamW, peak LR 3e-4 and an eight-epoch
maximum with early stopping. Epochs are bounded at 512 microbatches, so an epoch
need not traverse the complete dataset. All model parameters are updated. Four CPU
threads, a 0.35 process memory fraction and 100-ms batch pacing constrain load.
The thermal guard pauses at 62 C, resumes at 52 C and stops at 72 C or telemetry
failure. GPU readings are sampled and CPU temperature is not measured.

The [evaluator](../evaluation/evaluate_general_technical.py) fixes greedy decoding
before the comparison and evaluates both the original v3 and selected new
checkpoint. Trained prompt checks, seen-fact paraphrases, greeting paraphrases
and the eight unseen concepts are separate groups. Exact match is strict text
agreement and F1 is word overlap, not expert semantic grading. A success on
`hi` is a trained-behavior smoke check, not evidence of generalization.

## Run the local checkpoint

After training completes, stop the previous backend with Ctrl+C and run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_local_backend.ps1 -Port 8001
```

The [launcher](../scripts/start_local_backend.ps1) loads
`experiments/general_technical_refined/best_checkpoint.pt` on CPU at
`http://127.0.0.1:8001` with the command above. It fails clearly if the file is missing. Check `/model` to
verify the loaded checkpoint; a running server keeps its existing weights until
restarted. To load another checkpoint, pass `-Checkpoint path/to/checkpoint.pt`.

Add `MINIGPT_API_TARGET=http://127.0.0.1:8001` to `frontend/.env.local` to connect
the playground to this backend. The setting is local and ignored by Git. Without
it, the frontend retains its normal port-8000 target. This lets an existing backend
continue running while the new checkpoint is tested on a separate port.

In a second terminal:

```powershell
cd frontend
npm run dev
```

Refresh the playground. Model generation is the default, with temperature zero,
top-k off and repetition penalty one, matching evaluation. Keep a sufficient
output budget (the UI defaults to 100 new tokens). The optional technical catalog
is a separate lookup mode and does not test neural generation.
