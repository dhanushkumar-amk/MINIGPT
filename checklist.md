# MiniGPT Project Checklist

Based on `plan.md`, this checklist breaks the project into phases. Check off each item as you complete it.

**Audited December 4, 2026: 156 of 158 items complete.** Reliable generated
technical answers remain unfinished; the demonstration video is deferred by the
user. See the [evidence and verification audit](evaluation/results/checklist_audit/report.md).

A checked item means a capability was implemented or an experiment was completed
within its documented scope. It does not mean every option is enabled in the
current model or that generated answers are reliable. The current local model is
the 13.9M-parameter baseline, with 31M Wikipedia targets followed by QA adaptation;
it serves CPU FP32 on port 8003. Modern architectures, quantization and GPU kernels
have separate experiments. The published Hugging Face checkpoint is the older v3
release; the current QA weights remain local.

## Phase 1: Set Up the Project

- [x] Create the project folders for `data`, `tokenizer`, `model`, `training`, `inference`, `evaluation`, `api`, and `frontend`.
- [x] Set up Python 3.11 and install the core dependencies: PyTorch, NumPy, Hugging Face Datasets, FastAPI, and Pytest.
- [x] Add configuration files for the debug, small, medium, and large models.
- [x] Add a README with setup instructions and an overview of the project.
- [x] Record the data sources and their licenses.

## Phase 2: Prepare the Data

- [x] Download TinyStories as the initial dataset.
- [x] Support loading text, JSON, and JSONL files.
- [x] Normalize Unicode text and clean unnecessary whitespace.
- [x] Remove empty documents and duplicates.
- [x] Split the data into training, validation, and test sets.
- [x] Make the split reproducible with a fixed random seed.
- [x] Save the processed data and dataset statistics.

## Phase 3: Build the Tokenizer

- [x] Implement a basic Byte Pair Encoding tokenizer.
- [x] Train it on the prepared text.
- [x] Add special tokens such as `<bos>`, `<eos>`, `<pad>`, `<user>`, and `<assistant>`.
- [x] Implement text encoding and decoding.
- [x] Save and reload the tokenizer configuration and vocabulary.
- [x] Measure how efficiently the tokenizer represents the dataset.

## Phase 4: Implement the Model

Build and check the model one component at a time:

- [x] Create the model configuration and parameter-count calculation.
- [x] Implement token embeddings.
- [x] Implement learned positional embeddings.
- [x] Implement causal self-attention.
- [x] Extend attention to multiple heads.
- [x] Implement the feed-forward network.
- [x] Add layer normalization and residual connections.
- [x] Combine the components into decoder blocks and a GPT model.
- [x] Start with the debug configuration and confirm that the model can produce next-token logits.

## Phase 5: Pretrain the Model

- [x] Create the dataset loader that forms input and next-token target sequences.
- [x] Implement the training loop and validation-loss calculation.
- [x] Add the optimizer, learning-rate schedule, and gradient clipping.
- [x] Add mixed-precision training and gradient accumulation.
- [x] Log losses, learning rate, throughput, and GPU memory usage.
- [x] Train the debug model first.
- [x] Once the pipeline works, train the recommended MiniGPT-M configuration.
- [x] Save checkpoints so training can resume after interruption.

## Phase 6: Fine-Tune the Model

- [x] Prepare instruction and response examples in the planned chat format.
- [x] Add a technical-support Q&A dataset with supporting documentation and fixed train/validation/test splits.
- [x] Implement supervised fine-tuning (SFT).
- [x] Mask loss on prompt tokens so the model learns from assistant responses.
- [x] Compare fine-tuned results with the pretrained model.
- [x] Experiment with LoRA to reduce the number of trainable parameters.

## Phase 7: Build Text Generation

- [x] Implement autoregressive generation.
- [x] Add temperature, top-k, top-p, and repetition-penalty sampling.
- [x] Support end-of-sequence stopping and maximum generation length.
- [x] Add KV caching to speed up token-by-token generation.
- [x] Measure generation latency, tokens per second, and memory use.

## Phase 8: Evaluate and Compare

- [x] Calculate validation and test loss and perplexity.
- [x] Evaluate generated text for coherence, repetition, prompt relevance, and EOS behavior.
- [x] Record model and generation settings for each evaluation.
- [x] Benchmark training speed, inference speed, and GPU memory usage.
- [x] Compare experiments such as KV cache on/off, FP32/FP16, and full fine-tuning/LoRA.
- [x] Save results in JSON and CSV.

## Phase 9: Try Modern Transformer Options

After the baseline model works:

- [x] Add configurable alternatives such as RoPE, RMSNorm, SwiGLU, and PyTorch SDPA.
- [x] Change one major component per experiment.
- [x] Keep the data split, tokenizer, and training token budget consistent when comparing.
- [x] Record each configuration and its quality and speed results.

## Phase 10: Track Experiments

- [x] Give every run a unique experiment ID.
- [x] Save model, training, and dataset configuration with each run.
- [x] Track training and validation loss, learning rate, throughput, and memory.
- [x] Save checkpoints and sample generations.
- [x] Make it possible to compare runs.

## Phase 11: Create the API

- [x] Build a FastAPI server that loads the model at startup.
- [x] Add endpoints for health, model information, generation, chat, and tokenization.
- [x] Validate inputs and enforce context and generation limits.
- [x] Support streaming generation.
- [x] Return structured errors and generation metrics.
- [x] Add optional TechQA lookup to ground matching technical questions and show the source record.

## Phase 12: Create the Playground

Build the frontend after training and inference work:

- [x] Add a model playground for prompts and generation settings.
- [x] Add streaming output, stop, regenerate, and copy controls.
- [x] Add a tokenizer visualizer showing token IDs and boundaries.
- [x] Add training and benchmark dashboards.
- [x] Add a model information page with configuration, data, and limitations.

## Phase 13: Package and Document

- [x] Document how to prepare data, train, fine-tune, evaluate, and run the API ([development guide](docs/development_guide.md), [QA methodology](docs/qa_recovery.md), [local startup](docs/local_qa_playground.md)).
- [x] Include reproducible configurations and experiment results ([configurations](configs), [latest training report](evaluation/results/qa_recovery_31m/report.md)).
- [x] Add automated tests and code-quality checks ([CI workflow](.github/workflows/ci.yml): pytest, Python compilation and frontend TypeScript/build checks).
- [x] Optionally package the project with Docker ([Dockerfile](Dockerfile), [successful container verification](evaluation/results/production/container_validation.json)).
- [x] Publish the code and any shareable model artifacts ([GitHub](https://github.com/dhanushkumar-amk/MINIGPT), [v3 Hugging Face publication receipt](evaluation/results/technical_v3/huggingface_upload.json)).

## Phase 14: Model Quality Improvement

- [x] Investigate repetitive text generation ([findings](evaluation/repetition_investigation.md)).
- [x] Verify instruction formatting and prompt-loss masking ([findings](evaluation/repetition_investigation.md)).
- [x] Improve technical pretraining data with leakage-aware TechQA documentation splits and TinyStories replay ([report](evaluation/technical_continuation_report.md)).
- [x] Implement and run continued pretraining on technical documents ([report](evaluation/technical_continuation_report.md)).
- [x] Compare full fine-tuning and LoRA ([benchmark](evaluation/results/technical_quality/report.md)).
- [x] Tune temperature, top-k, top-p and repetition penalty on validation data ([benchmark](evaluation/results/technical_quality/report.md)).
- [x] Evaluate technical answers on held-out test data ([benchmark](evaluation/results/technical_quality/report.md)).
- [x] Evaluate retrieval accuracy proxies, coverage, answer overlap and confidence thresholds ([benchmark](evaluation/results/technical_quality/report.md)).

### Technical v2 training follow-up

- [x] Prepare source-grouped Python/SQL technical data and context-grounded QA.
- [x] Add temperature monitoring, paced batches and cooldown/stop controls.
- [x] Complete technical continuation and matched full-SFT/LoRA runs.
- [x] Save held-out evaluations, temperature logs and [training results](evaluation/results/technical_v2/report.md).
- [ ] Achieve reliable technical answers: the current 31M + QA model scores 0/28 exact on repeated held-out public QA, with all 20 reviewed public/authored outputs incorrect or irrelevant; 12/13 known prompts are correct ([current QA report](evaluation/results/qa_recovery_31m/report.md)). The older v3 fresh test was 0/16 ([v3 report](evaluation/results/technical_v3/report.md)).

### Technical v3 follow-up

- [x] Review validation failures and reduce repetitive refusal training.
- [x] Expand short-answer data and reserve fresh source-held-out validation/test sets.
- [x] Run a temperature-monitored controlled training experiment with early stopping.
- [x] Add a finite source-backed technical catalog to the demo with explicit abstention.
- [x] Publish the experimental checkpoint and [verification receipt](evaluation/results/technical_v3/huggingface_upload.json).

## Phase 15: Inference Engineering

Implementation details, supported devices, and checks: [inference runtime](evaluation/inference_runtime_report.md).

- [x] Implement KV cache.
- [x] Implement separate prefill and decode phases.
- [x] Implement efficient KV cache memory management.
- [x] Integrate PyTorch Scaled Dot-Product Attention (SDPA).
- [x] Implement FP16 and BF16 inference.
- [x] Implement INT8 weight quantization.
- [x] Implement INT4 quantization (optional).
- [x] Implement request queuing.
- [x] Implement continuous batching.
- [x] Implement concurrent request handling.
- [x] Implement streaming request cancellation.

## Phase 16: Modern Transformer Architecture

[Matched-budget comparison and validation](evaluation/modern_architecture_report.md).

- [x] Implement Rotary Positional Embeddings (RoPE).
- [x] Implement RMSNorm.
- [x] Implement SwiGLU feed-forward network.
- [x] Implement Grouped Query Attention (GQA).
- [x] Implement configurable baseline and modern architectures.
- [x] Train and compare both architectures under matched budgets.

## Phase 17: Evaluation and Benchmarking

[Measured results, methodology, and reproducible reports](evaluation/results/phase17/report.md).

- [x] Measure Time to First Token (TTFT).
- [x] Measure Time per Output Token (TPOT).
- [x] Measure inference tokens per second.
- [x] Measure training tokens per second.
- [x] Measure P50, P95 and P99 latency.
- [x] Measure peak GPU memory consumption.
- [x] Benchmark KV cache enabled vs disabled.
- [x] Benchmark manual attention vs SDPA.
- [x] Benchmark FP32 vs FP16 vs INT8.
- [x] Compare model size and quality after quantization.
- [x] Measure concurrent request throughput.
- [x] Measure validation loss and perplexity.
- [x] Measure repetition rate and technical answer accuracy.
- [x] Generate reproducible benchmark reports.

## Phase 18: Training Infrastructure

[Verification, profiling, and run evidence](evaluation/training_infrastructure_report.md).

- [x] Verify learning rate warmup and cosine scheduling.
- [x] Verify gradient accumulation and mixed precision.
- [x] Verify checkpoint resumption correctness.
- [x] Implement early stopping.
- [x] Implement configurable training experiments.
- [x] Implement automatic benchmark logging.
- [x] Implement training and inference GPU profiling.

## Phase 19: Production Readiness

[Implemented features, tests, load results, and deployment limits](evaluation/production_readiness_report.md).

- [x] Implement OpenAI-compatible completion endpoints.
- [x] Implement API authentication and rate limiting.
- [x] Implement request validation and error handling.
- [x] Implement health and readiness endpoints.
- [x] Implement Prometheus metrics.
- [x] Implement unit and integration tests.
- [x] Implement inference load testing.
- [x] Add Docker support.
- [x] Implement GitHub Actions CI/CD.

## Phase 20: Documentation and Resume Preparation

[Architecture](docs/architecture.md), [methodology](docs/training_methodology.md), [model card](MODEL_CARD.md), and [resume evidence](docs/resume_bullets.md).

- [x] Create detailed system architecture diagrams.
- [x] Document training and fine-tuning methodology.
- [x] Publish a research checkpoint on Hugging Face ([technical v3](https://huggingface.co/Dhanushkumaramk/minigpt-techqa/tree/main/technical-v3); remote weight hash verified).
- [x] Create a model card with limitations.
- [x] Document benchmark methodology and results.
- [x] Add benchmark comparison charts to README.
- [ ] Record a project demonstration video (deferred by user).
- [x] Write resume bullets using measured improvements.

## Phase 21: Advanced CUDA Optimization

[Implementation guide](docs/cuda_kernel_guide.md) and [measured kernel/graph comparisons](evaluation/results/cuda_kernels/report.md).

- [x] Provide CUDA programming fundamentals and runnable kernel examples ([guide](docs/cuda_kernel_guide.md)).
- [x] Profile GPU operations using NVIDIA Nsight tools (Nsight Systems CUDA/NVTX capture saved and trace hash verified; [evidence](evaluation/results/cuda_kernels/nvidia_profile.json)). Nsight Compute hardware counters remain unavailable under the current Windows permissions; they are not claimed as captured.
- [x] Implement custom Triton kernels.
- [x] Implement optimized RMSNorm kernel.
- [x] Implement optimized SwiGLU kernel.
- [x] Implement kernel fusion.
- [x] Experiment with CUDA Graphs.
- [x] Benchmark custom kernels against PyTorch operations.

## Suggested Starting Order

For a manageable first milestone, focus on the early pipeline:

1. Set up the project and configuration.
2. Prepare a small TinyStories dataset sample.
3. Train and save the tokenizer.
4. Implement the debug model.
5. Run one short pretraining session.
6. Generate a sample and calculate validation loss.

Then expand to MiniGPT-M, fine-tuning, evaluation, and deployment.
