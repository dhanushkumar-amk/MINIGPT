# Training infrastructure verification

Date: 2026-12-03. GPU: NVIDIA GeForce RTX 3050. PyTorch 2.11.0+cu128.

## Verified behavior

The focused suite verifies warmup boundaries, cosine decay and the minimum-LR
floor. Scheduler steps follow successful optimizer updates. FP16 overflow tests
confirm skipped optimizer steps do not advance either the schedule or global step.

Accumulation matches a larger batch with unequal counts of supervised tokens,
including masked targets and a final incomplete accumulation group. FP16 and BF16
execute real CUDA training updates. FP16 uses GradScaler; BF16 does not.

Checkpoint tests compare uninterrupted training with interrupted/resumed training
under dropout in CPU FP32, CUDA FP16 and CUDA BF16. Model parameters, AdamW state,
scheduler state and scaler state match exactly in these tests. Python, NumPy and
PyTorch host RNG restoration is also checked. The fixed-order DataLoader has its
own generator to avoid perturbing dropout RNG when reconstructing its iterator.
Checkpoint writes now replace files atomically after a successful temporary write.

Exact pretraining resumption requires the same model, data order, accumulation
settings, and original total schedule budget. The runner rejects a changed saved
`--max-steps` budget; use `--initialize-from` to start a new schedule. General
shuffled/multiworker sampler resumption is not implemented. Checkpoints are taken
at optimizer boundaries, not midway through accumulated gradients.

## Early stopping

`Trainer.fit` supports `early_stopping_patience`, `early_stopping_min_delta`, and
`best_checkpoint_callback`. Improvements must exceed min_delta. Training stops
after the configured number of consecutive validation epochs without improvement.
SFT reads those fields from its YAML and writes `best_checkpoint.pt`, alongside
the final checkpoint and completed/best epoch metadata. Best weights are not
automatically restored into the final model. A LoRA best checkpoint contains the
training model with adapter layers; its standalone final adapter remains separate.

The deliberately strict `configs/sft_early_stopping_smoke.yaml` completed two of
four requested epochs, selected epoch one, and stopped as expected. Its min_delta
of 100 is a control-flow diagnostic, not a recommended training setting. The SFT
optimizer-update budget now counts partial groups separately for every epoch.

## Configured experiments and automatic logging

```powershell
.\.venv\Scripts\python.exe -m training.run_experiments configs/training_experiments.yaml
```

The manifest selects pretraining or SFT arguments and an optional benchmark module.
Each experiment saves its command, configuration snapshots, epoch metrics in
JSONL/CSV, training log, benchmark log and benchmark completion status. Completed
run directories are protected from overwriting; change the example experiment name
or output root for a new run. The optional module can be the Phase 17 benchmark
suite or the profiling runner. The supplied example ran eight pretraining
microbatches and automatically launched profiling successfully.

## Training and inference GPU profiling

```powershell
.\.venv\Scripts\python.exe -m evaluation.profile_runtime
```

The profiler records CPU and CUDA activities, tensor shapes and memory for three
training steps and three cached generation calls after separate warmups. Detailed
Chrome traces stay in ignored experiment directories; a tracked summary records
top operations, device times, peak GPU allocation, workload settings and versions:
[profile summary](results/training_infrastructure/profile.json).

This uses random debug weights and synthetic tokens. Profiling adds overhead and
does not establish throughput or model quality; Phase 17 contains those benchmarks.
The example profile is a separate workload from its preceding configured training
run, with its own config recorded explicitly.

## Reproduction

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest evaluation/test_training_infrastructure.py evaluation/test_benchmark_suite.py evaluation/test_modern_architecture.py evaluation/test_inference_runtime.py -q
```

24 checks passed on this machine, including CUDA tests. CPU-only environments skip
CUDA-only checks. [JUnit results](results/training_infrastructure/tests.xml) and
[run evidence](results/training_infrastructure/verification.json) preserve the
results. Existing dynamic INT8 tests emit PyTorch deprecation warnings.
