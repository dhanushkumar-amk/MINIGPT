# Local QA playground

The QA checkpoints are experimental. Recovery of known prompts is not evidence
of reliable answers to new questions. Read the
[QA methodology](qa_recovery.md),
[pilot results](../evaluation/results/qa_recovery/report.md) and frozen
[serving selection rule](../evaluation/results/qa_serving/selection_protocol.json).

The two QA branches are compared on the same free-running validation questions.
Only retention-eligible candidates enter the comparison; higher validation score
wins, with an exact tie favoring the 31M branch. Final test/semantic-review results
do not choose the checkpoint. Source weights and old services are preserved.

## Start locally

From the repository root, using the existing virtual environment and local
trained checkpoints:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_qa_backend.ps1 -Port 8003
```

The launcher reads the locally generated `experiments/qa_recovery_serving.json`
and verifies the selected checkpoint hash before starting. Without that manifest,
it expects the final QA checkpoint at
`experiments/qa_recovery_31m/replay_every_4/best.pt`. These local weights are not
downloaded by a Git clone. An explicit `-Checkpoint path/to/model.pt` overrides
the selection.

Set the following line in `frontend/.env.local`, preserving any other settings:

```dotenv
MINIGPT_API_TARGET=http://127.0.0.1:8003
```

In a second terminal:

```powershell
cd frontend
npm run dev
```

Open **http://127.0.0.1:5173** and refresh an already open tab. Auto input mode
uses the trained chat template when `qa_finetuned` is true, even when the metadata
also records Wikipedia pretraining. Defaults are greedy temperature zero, top-p
one, top-k off and repetition penalty one. Keep the optional technical catalog
unchecked to measure model generation; it is a separate lookup system.

## Verify the connection

```powershell
Invoke-RestMethod http://127.0.0.1:8003/health/ready
Invoke-RestMethod http://127.0.0.1:5173/api/model | Select-Object checkpoint, checkpoint_metadata
```

The model response should contain the frozen chosen checkpoint path and
`qa_finetuned: true`. A running server keeps the weights it loaded at startup.
To inspect an older backend, change only `MINIGPT_API_TARGET` to its port and
restart/refresh Vite as needed; the older services are independent.

For the real HTTP smoke check (three concurrent streams, deterministic
stream/non-stream agreement, disconnect/followup, readiness and metrics):

```powershell
.\.venv\Scripts\python.exe -m evaluation.verify_local_qa --frontend http://127.0.0.1:5173 --backend http://127.0.0.1:8003
```

This writes `evaluation/results/qa_serving/local_verification.json` and preserves
an existing receipt. It is a small functional check, not a load benchmark or
held-out accuracy evaluation. The disconnect check observes HTTP behavior rather
than inspecting scheduler memory directly.

## Reproduce the serving decision

The comparison rule must be frozen before the final branch's validation answers
are generated. Existing completed evidence is deliberately preserved:

```powershell
.\.venv\Scripts\python.exe -m evaluation.select_qa_serving --freeze-protocol
# Complete the QA pilot and final QA training/validation first.
.\.venv\Scripts\python.exe -m evaluation.select_qa_serving
```

Use a fresh experiment/evidence namespace for a new protocol rather than deleting
old results. The selector reads only validation selections and verifies weight
hashes; it never reads final test scores.
