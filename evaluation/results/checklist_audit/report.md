# Checklist audit: implementation versus answer quality

Audited December 4, 2026 against code commit `cdcd811e831f8919f1cf48251df6d25e4af6ad69`, the saved experiment evidence and the running local services.

**156 of 158 items are complete. The project is not fully complete: reliable generated technical answers remain unmet, and the demonstration video is deferred by the user.**

A checked item means the stated implementation or experiment exists within its documented scope. It does not mean every feature is enabled in the current checkpoint, nor does it establish general answer accuracy. The audit reviewed source and existing reports at phase level, verified evidence paths, and ran the complete local test suite; it did not repeat all historical training or benchmark experiments.

## Remaining work

1. **Reliable generated technical answers.** The current model has 12/13 exact matches on known prompts but 0/28 on repeated held-out public QA. All 20 reviewed public/authored outputs were incorrect or irrelevant. [Current benchmark](../qa_recovery_31m/report.md). No broad quality target is marked achieved.
2. **Demonstration video.** Still deferred by the user; no recording is claimed.

## Fresh verification

| Check | Result |
|---|---|
| Full local Python suite | 68 passed, zero failed/errors/skipped; includes CUDA mixed precision/resumption, Triton, runtime and API checks |
| Frontend prompt tests | Five passed |
| Frontend TypeScript/production build | Passed; existing bundle-size advisory remains |
| Backend readiness | HTTP 200 on port 8003 |
| Frontend and proxy | HTTP 200 on port 5173; proxy reports the selected 31M QA checkpoint |
| Current model identity | 13,891,584 parameters, vocabulary 8,192, context 256; QA metadata true |
| Current weight integrity | Disk SHA256 matches the frozen serving selection |
| Nsight Systems trace | Exists locally; SHA256 matches the capture receipt |
| Remote CI for reviewed code | Run 19 test/frontend/container jobs all succeeded; queried separately from local tests |

The full test run includes real CUDA FP16/BF16 update and checkpoint-resumption cases and Triton correctness cases; none were skipped. The two Python warnings concern the existing legacy dynamic INT8 API. A passing suite verifies the tested behavior, not every possible device, workload or public deployment scenario.

[JUnit results](tests.xml), [structured audit and per-item evidence](audit.json), [remote CI evidence](github_actions.json).

## Current model and setup scope

- The active checkpoint is `experiments/qa_recovery_31m/replay_every_4/best.pt`, served as CPU FP32. It is the baseline with learned positions, LayerNorm, GELU and manual attention. RoPE, RMSNorm, SwiGLU, GQA, SDPA, reduced inference precision and quantization are available as separately configured/tested options, not all enabled in these weights.
- The 31M quota is raw Wikipedia next-token training. Final QA adds 956,612 answer targets plus 472,064 replay targets over four epochs; those repeated presentations are accounted separately.
- Exact resume tests cover fixed-order loaders under their original settings. The QA/Wikipedia pilot runners do not expose general exact resumption of arbitrary shuffled loaders; starting a new schedule from saved weights is a separate operation.
- CPU INT8/INT4 consume native packed kernels. The portable CUDA quantization path reconstructs floating-point weights for computation; no accelerated integer CUDA GEMM is claimed. KV storage is preallocated by cohort, not paged.
- The current QA checkpoint remains local. The checked Hugging Face publication item is satisfied by the older technical-v3 research release and its existing receipt; the remote weights were not rehashed in this audit.
- Historical Docker runtime verification used the earlier full-SFT checkpoint. The reviewed-code CI built/published its container, while the current QA playground runs through the native CPU backend. This audit did not rerun the current QA weights inside Docker.
- Nsight Systems CUDA/NVTX capture is complete. Nsight Compute hardware counters remain blocked by Windows permissions; CPU sampling/context-switch tracing was disabled.
- The modern-architecture comparison used a small matched 16,384-target budget. CUDA Graphs/kernel timings are fixed-workload experiments, not proof of an end-to-end production throughput gain.

### Repeated live failure check

Both requests used the trained chat template, greedy decoding, a 64-token budget and no catalog lookup:

| Prompt | Actual model output |
|---|---|
| WHAT IS AI | ASA ASA AS AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA |
| What is artificial intelligence? | Artificial intelligence is the field of building systems that perform tasks associated with human intelligence. |

This repeats an already reported failure and a known trained wording. It is not a fresh held-out benchmark or a new accuracy estimate. It demonstrates why the reliable-answer checkbox remains open even though the engineering tests pass.

## Phase evidence index

These links identify the principal reviewed source/report evidence for each phase; the structured audit maps every checklist item to its phase evidence.

| Phase | Checked / total | Principal evidence |
|---|---:|---|
| 1: Project setup | 5/5 | [README.md](../../../README.md); [requirements.txt](../../../requirements.txt); [medium.yaml](../../../configs/medium.yaml); [DATA_SOURCES.md](../../../DATA_SOURCES.md) |
| 2: Data preparation | 7/7 | [load_documents.py](../../../data/load_documents.py); [split_dataset.py](../../../data/split_dataset.py); [development_guide.md](../../../docs/development_guide.md) |
| 3: Tokenizer | 6/6 | [bpe.py](../../../tokenizer/bpe.py); [tokenizer.json](../../../tokenizer/tokenizer.json); [tokenizer_efficiency.json](../../../evaluation/results/tokenizer_efficiency.json) |
| 4: Baseline model | 9/9 | [transformer.py](../../../model/transformer.py); [attention.py](../../../model/attention.py); [config.py](../../../model/config.py) |
| 5: Pretraining | 8/8 | [pretrain.py](../../../training/pretrain.py); [trainer.py](../../../training/trainer.py); [lm_metrics.json](../../../evaluation/results/lm_metrics.json) |
| 6: Fine-tuning | 6/6 | [sft_dataset.py](../../../data/sft_dataset.py); [sft.py](../../../training/sft.py); [lora.py](../../../training/lora.py); [report.md](../../../evaluation/results/technical_quality/report.md) |
| 7: Text generation | 5/5 | [generation.py](../../../inference/generation.py); [cache.py](../../../model/cache.py); [performance_benchmark.json](../../../evaluation/results/performance_benchmark.json) |
| 8: Evaluation | 6/6 | [lm_metrics.json](../../../evaluation/results/lm_metrics.json); [generation_quality.json](../../../evaluation/results/generation_quality.json); [report.md](../../../evaluation/results/phase17/report.md) |
| 9: Modern options | 4/4 | [modern_architecture_report.md](../../../evaluation/modern_architecture_report.md); [modern_architecture_comparison.json](../../../evaluation/results/modern_architecture_comparison.json) |
| 10: Experiment tracking | 5/5 | [experiment_tracking.py](../../../training/experiment_tracking.py); [run_comparison.json](../../../evaluation/results/run_comparison.json) |
| 11: API | 6/6 | [server.py](../../../api/server.py); [production_readiness_report.md](../../../evaluation/production_readiness_report.md) |
| 12: Playground | 5/5 | [App.tsx](../../../frontend/src/App.tsx); [generation.ts](../../../frontend/src/generation.ts); [local_verification.json](../../../evaluation/results/qa_serving/local_verification.json) |
| 13: Packaging and documentation | 5/5 | [development_guide.md](../../../docs/development_guide.md); [ci.yml](../../../.github/workflows/ci.yml); [Dockerfile](../../../Dockerfile); [container_validation.json](../../../evaluation/results/production/container_validation.json); [huggingface_upload.json](../../../evaluation/results/technical_v3/huggingface_upload.json) |
| 14: Model quality | 17/18 | [report.md](../../../evaluation/results/technical_quality/report.md); [report.md](../../../evaluation/results/technical_v3/report.md); [report.md](../../../evaluation/results/qa_recovery_31m/report.md) |
| 15: Inference engineering | 11/11 | [runtime.py](../../../inference/runtime.py); [scheduler.py](../../../inference/scheduler.py); [inference_runtime_report.md](../../../evaluation/inference_runtime_report.md) |
| 16: Modern architecture | 6/6 | [modern_architecture_report.md](../../../evaluation/modern_architecture_report.md); [modern_architecture_comparison.json](../../../evaluation/results/modern_architecture_comparison.json) |
| 17: Benchmarks | 14/14 | [report.md](../../../evaluation/results/phase17/report.md); [benchmark.json](../../../evaluation/results/phase17/benchmark.json) |
| 18: Training infrastructure | 7/7 | [training_infrastructure_report.md](../../../evaluation/training_infrastructure_report.md); [verification.json](../../../evaluation/results/training_infrastructure/verification.json) |
| 19: Production features | 9/9 | [production_readiness_report.md](../../../evaluation/production_readiness_report.md); [container_validation.json](../../../evaluation/results/production/container_validation.json); [ci.yml](../../../.github/workflows/ci.yml) |
| 20: Documentation and presentation | 7/8 | [architecture.md](../../../docs/architecture.md); [qa_recovery_model_card.md](../../../docs/qa_recovery_model_card.md); [resume_bullets.md](../../../docs/resume_bullets.md); [huggingface_upload.json](../../../evaluation/results/technical_v3/huggingface_upload.json) |
| 21: CUDA experiments | 8/8 | [triton_kernels.py](../../../inference/triton_kernels.py); [report.md](../../../evaluation/results/cuda_kernels/report.md); [nvidia_profile.json](../../../evaluation/results/cuda_kernels/nvidia_profile.json) |

## Checklist corrections

The five Phase 13 items were stale unchecked entries; the code, documentation, configurations, tests, container receipt and v3 publication receipt support marking them complete. The Phase 21 Nsight item was also stale: its capture receipt and trace already exist. The CUDA guide and production report were updated to distinguish the original missing/stopped-tool state from the completed follow-up evidence. The reliable-answer item was updated to reflect the current 31M QA results instead of describing the old v3 test as the latest result.

Use [Auto (chat)](../../../docs/local_qa_playground.md) in the playground for the current QA checkpoint. Training remains stopped; this audit did not launch another training run.
