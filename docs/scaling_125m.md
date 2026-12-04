# Scaling MiniGPT to approximately 125 million parameters

The new [125M configuration](../configs/125m.yaml) contains exactly
**124,693,504 parameters**, verified against an instantiated module on the meta
device and the actual GPU training model. It is a separate architecture and
training branch from the existing 13.9M model.

| Setting | 13.9M baseline | New 125M branch |
|---|---:|---:|
| Transformer blocks | 6 | 12 |
| Hidden width | 384 | 896 |
| Attention heads / KV heads | 6 / 6 | 14 / 14 |
| Head dimension | 64 | 64 |
| Feed-forward width | 1,536 | 3,648 |
| Vocabulary | 8,192 | 8,192 |
| Context | 256 | 256 |
| Attention backend | Manual by default | PyTorch SDPA |
| Position / norm / activation | Learned / LayerNorm / GELU | Learned / LayerNorm / GELU |

Both configurations tie input/output embeddings and use training dropout 0.1.
Existing 13.9M weights do not fit the larger tensor shapes. This pilot initializes
the larger architecture randomly; it reuses the tokenizer and prepared corpus,
not the older weights or their 31M training count.

## Completed local pilot

All three gates passed on December 4, 2026. The full local regression suite also
passed **73 tests**, including the new architecture/count and token-budget checks.

| Measurement | Result |
|---|---:|
| Pilot training targets | 262,144 |
| Optimizer updates | 128 |
| Training-loop duration, including pacing/cooldowns/checkpoint saves | 513.64 seconds |
| Elapsed-time training throughput | 510.36 targets/s |
| Peak allocated GPU tensors during pilot | 2,297.56 MiB (about 2.24 GiB) |
| One-window memorization | 99.61% next-token accuracy after 112 updates |
| Wikipedia validation loss | 9.5521 to 4.0202 |
| Wikipedia validation perplexity | 14,073.81 to 55.71 |
| Wikipedia test perplexity | 14,130.40 to 57.58 |
| GPU temperature samples across the three stages | 41-62 C |

The thermal guard paused the pretraining run twice at 62 C, resuming at 52 C.
Cooldown time remains in the reported duration. The memorization result is on
one exact training window, and the perplexities measure text prediction; neither
establishes general question-answering quality. The checkpoint is saved locally
and the playground still selects the earlier 13.9M QA model.

## Staged verification

The [pilot settings](../configs/125m_pilot.yaml) specify three separate processes,
each starting from the same seed-223 random weights:

1. **Memory and real updates:** three BF16 updates on one complete training window,
   including full AdamW state allocation, finite losses and finite final weights.
2. **Memorization diagnostic:** deliberately overfit that training-only window.
   Check every 16 updates; pass at loss at most 0.2 and teacher-forced token
   accuracy at least 95%, with a 160-update cap. Preserve a generated continuation.
3. **Fresh pretraining pilot:** discard diagnostic weights and train exactly
   262,144 Wikipedia targets, then evaluate the frozen validation and test prefixes.
   The serving model is not changed by these checks.

The selected corpus uses the first 262,145 IDs of the existing WikiText training
stream, giving 262,144 shifted targets. Validation and test each score 8,192
targets from separate official source partitions. The original stream/selection
hashes are recorded. These evaluation samples overlap previous project
evaluations, so they are repeated diagnostics, not newly collected untouched tests.

The memorization stage can prove that a model learns its training sample. Its
accuracy must never be reported as held-out QA accuracy. Passing the pretraining
pilot means the infrastructure and short-run learning checks passed; it does not
establish fluent language generation or useful general answers.

## Hardware and load limits

The local device is an RTX 3050 with 8GB VRAM. Settings use BF16 autocast, FP32
parameters/Adam states, microbatch one, context 256 and four CPU threads. Pilot
gradient accumulation is eight, giving 2,048 targets per full update. AdamW
foreach is disabled to reduce temporary workspace.

The new process memory cap is 55% of device memory, separate from the old model's
35% training setting. Actual GPU allocations and reserved memory are measured;
neither is a complete measurement of total device usage. Batch pacing is 150 ms.
The guard pauses at 62 C, resumes at 52 C and stops at 72 C or telemetry failure.
Temperature samples can miss peaks, and CPU temperature is not measured.

## Reproduce

From the repository root with the existing virtual environment, tokenizer and
WikiText streams:

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation/test_scale_pilot.py -q
powershell -ExecutionPolicy Bypass -File scripts/run_125m_pilot.ps1
```

Existing completed or failed stages are preserved. To repeat all stages, choose
fresh experiment and result directories:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_125m_pilot.ps1 -OutputDir experiments/minigpt_125m_repeat -ResultsDir evaluation/results/minigpt_125m_repeat
```

Individual stages can also be run sequentially:

```powershell
.\.venv\Scripts\python.exe -m training.scale_pilot --stage memory
.\.venv\Scripts\python.exe -m training.scale_pilot --stage overfit
.\.venv\Scripts\python.exe -m training.scale_pilot --stage pretrain
.\.venv\Scripts\python.exe -m evaluation.report_scale_pilot
```

The runner gates later stages on successful earlier checks. Each process uses
the same frozen protocol, selected data hashes and initial parameter digest.
Progress snapshots include optimizer, scheduler, scaler and RNG state; this
staged runner does not implement exact interrupted-run resumption. A failed run
must be investigated and repeated in a separate namespace.

## Artifacts and next decision

The final pilot checkpoint is local at
`experiments/minigpt_125m/pilot_checkpoint.pt`. It includes optimizer state, so
its file size is larger than the FP32 weights alone. Weights and token streams
are ignored by Git. Source, selected-data provenance, measurements and plots
are tracked under [the pilot report](../evaluation/results/minigpt_125m/report.md).

Before a larger run, use measured throughput, peak allocation and temperature
behavior to choose a bounded training budget. Continue from the larger model's
weights with an explicitly recorded schedule and data selection, then perform
QA adaptation and evaluate unseen questions. The 13.9M model's 31M-target history
is not transferred by changing a YAML file, and adding parameters does not
guarantee better answers.

Serving a future 125M checkpoint requires the matching `configs/125m.yaml` and
tokenizer. The current local QA launcher selects the medium 13.9M configuration;
passing only the larger checkpoint path to that launcher is not sufficient.
