# 125M MiniGPT: staged training pilot

**All three gates passed: real GPU updates, deliberate memorization, and bounded pretraining with improved validation loss.**
**This is not a generally useful or QA-trained model.** The existing 13.9M QA playground remains the selected serving model.

## Architecture and initialization

Actual module and analytical count: **124,693,504 parameters**. Twelve blocks, hidden width 896, fourteen attention heads (64 dimensions each), feed-forward width 3,648, vocabulary 8,192 and context 256. Learned positions, LayerNorm, GELU, tied embeddings and SDPA.
Each stage starts from the same seeded random weights, verified by an ordered parameter-name/shape/byte digest. Memory-test and memorization updates are discarded before the real pilot. No old 13.9M checkpoint is loaded; its 31M training count is not inherited.
Training uses the existing WikiText training stream prefix and tokenizer. Validation and test use separate official source partitions, each bounded to 8,192 targets. They overlap historical evaluation data used for the older model and are repeated project diagnostics, not newly collected untouched benchmarks.
The token budget, optimizer and checks were fixed before this run; test results do not tune the pilot.

![Memorization and pilot loss measurements](learning_checks.png)

## Measured gates

| Gate | Measurement | Result |
|---|---|---|
| GPU memory/update smoke | 3 BF16 batch-one updates; peak allocated GPU tensors 1978.33 MiB; peak reserved 2260.00 MiB | Passed |
| One-window memorization | Loss 9.3986 to 0.0322; token accuracy 99.61% after 112 updates | Passed |
| Fresh pretraining pilot | Exactly 262,144 targets; 128 optimizer updates; validation loss improved | Passed |

Memorization accuracy is teacher-forced next-token accuracy on the exact training window. It is not held-out QA accuracy. The generated continuation and reference are preserved in overfit.json.

## Pretraining results

| Split | Before loss | After loss | Before perplexity | After perplexity |
|---|---:|---:|---:|---:|
| validation | 9.5521 | 4.0202 | 14073.81 | 55.71 |
| test | 9.5561 | 4.0531 | 14130.40 | 57.58 |

Pilot loop: **513.64 seconds**, **510.4 targets/s**, **2297.56 MiB peak allocated GPU tensors**.
Duration includes data iteration, 150-ms batch pacing, thermal checks and periodic checkpoint saves; excludes data selection, before/after evaluation and final export. GPU allocation is not total device usage. All stages use microbatch one; pilot accumulation eight gives 2,048 supervised targets per full optimizer update.
Hardware: NVIDIA GeForce RTX 3050; PyTorch 2.11.0+cu128; CUDA 12.8. Peak pilot LR 3e-4, 16-update warmup, cosine decay to 3e-5, weight decay 0.1, seed 223. AdamW foreach is disabled to reduce temporary workspace.

GPU samples ranged **41-62 C** over 271 readings. Samples can miss peaks; CPU temperature is not measured. The guard pauses at 62 C, resumes at 52 C and stops at 72 C or telemetry failure.

## Artifacts and limits

Local checkpoint: `experiments\minigpt_125m\pilot_checkpoint.pt`. SHA256: `8f20393872ae31c23027e845394dc1b0e8047cad68ac36d8b453c08bc20eff6c`. It includes optimizer/scheduler/RNG state but this staged runner does not implement exact interrupted-run resumption; it preserves existing experiment directories.
The model has only this pilot training history. It has not received QA adaptation, has no established unseen-question accuracy, and has not been selected for the playground or published to Hugging Face. Its loss cannot be fairly compared with the older model trained on a different history and evaluation budget.
The next experiment should extend pretraining under a separately declared budget, followed by QA adaptation and fresh quality checks; passing this infrastructure pilot does not authorize a quality claim.

- [Frozen protocol](protocol.json), [selected data hashes and budgets](data_selection.json)
- [Memory check](memory.json), [memorization trace and example](overfit.json), [pilot measurements](pretrain.json)
- [Summary](summary.json) and [thermal samples](thermal_samples.csv)
- [Local verification](verification.json) and [full regression JUnit results](tests.xml)
- [Configuration and reproduction](../../../docs/scaling_125m.md)
