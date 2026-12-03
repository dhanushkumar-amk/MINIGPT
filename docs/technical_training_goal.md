# Technical model goal and training protocol

## Goal

Train the small MiniGPT medium checkpoint to give concise technical answers grounded
in supplied documentation, and decline when the documentation does not contain the
answer. Domains include Python programming, process/filesystem handling, networking
and SQL. This is a learning/research model with a 256-token context, not a general
technical assistant or an autonomous command executor.

## This training cycle

- Collect primary Python 3.11 and PostgreSQL 18 documentation, retaining source
  URLs, content hashes and source notices locally.
- Use 20 source-page groups for 60 short original factual Q&A pairs; keep source
  groups disjoint before expanding context variants and refusal examples.
- Train on 207 instruction examples, validate on 15, and evaluate once on 20 held-out
  examples. The held-out set has 12 answerable and eight unanswerable examples.
  Report answerable correctness and refusal results separately.
- Continue from the previous full-SFT checkpoint for 512 technical-document
  microbatches with 32 legacy technical documents and 128 story documents as replay.
- Train full SFT and rank-eight LoRA from that shared continued base, each with
  six epochs, batch one, gradient accumulation eight and 156 optimizer updates.
- Choose checkpoints by validation loss with a 0.01 minimum-improvement threshold, and decoding settings by a predeclared
  validation overlap-minus-repetition score. Test examples do not guide tuning.

The instruction set is synthetic and small. In-context access to a short authored
reference is part of the task; scores do not establish memorized technical knowledge
or generalization to unrestricted support requests. Legacy TechQA examples use only
the original training partition. Refusal questions share a generic form across
source pages, so refusal results are particularly narrow diagnostics.

## Conservative resource settings

Training uses BF16, four CPU threads, 35% of device memory as the PyTorch allocation
limit, and a 100-ms delay per microbatch. The memory limit does not cover other
processes or every driver allocation. NVIDIA telemetry is polled about every two
seconds. Training pauses at 62 C until at most 52 C, stops at 72 C, and aborts if
telemetry fails or cooldown exceeds five minutes. These are conservative project
limits, not a hardware temperature guarantee. CPU temperature is not measured.
Thermally paced throughput must not be compared directly with unrestricted benchmark
throughput. Sampling can miss brief peaks.

## Evidence and promotion

See [training results](../evaluation/results/technical_v2/report.md) for exact
metrics, selected checkpoints and sampled temperature bounds. Training completion
is distinct from meeting the answer-quality goal. Promotion to the API requires
review of held-out generated answers, commands and refusals; generated commands
are never executed by the evaluator. Existing serving defaults are not changed
by these experiments.

## Reproduce

```powershell
python -m data.prepare_technical_v2
python -m training.pretrain data/processed/technical_v2/documents tokenizer/tokenizer.json --model-config configs/medium.yaml --training-config configs/technical_v2_pretrain.yaml --output-dir experiments/technical_v2_continuation --train-documents 1000 --validation-documents 1000 --max-steps 512 --seed 42 --initialize-from experiments/quality_full/minigpt-medium_sft_checkpoint.pt
python -m training.sft data/processed/technical_v2/train.jsonl tokenizer/tokenizer.json experiments/technical_v2_continuation/minigpt-medium_checkpoint.pt --validation-dataset data/processed/technical_v2/validation.jsonl --model-config configs/medium.yaml --sft-config configs/technical_v2_sft.yaml --output-dir experiments/technical_v2_full
python -m training.sft data/processed/technical_v2/train.jsonl tokenizer/tokenizer.json experiments/technical_v2_continuation/minigpt-medium_checkpoint.pt --validation-dataset data/processed/technical_v2/validation.jsonl --model-config configs/medium.yaml --sft-config configs/technical_v2_sft.yaml --lora-rank 8 --lora-alpha 16 --output-dir experiments/technical_v2_lora
python -m evaluation.evaluate_technical_v2
```

Run sequentially and choose fresh output directories when repeating completed runs.
Old checkpoints and raw data are local prerequisites. The QA seed definitions,
preparation/evaluation code and config files are tracked; raw source documents and
checkpoints remain in ignored directories.

## Answer-focused v3 follow-up

A later run expanded short-answer data and reduced refusal frequency. See the [v3 report](../evaluation/results/technical_v3/report.md). The model still failed exact answer generation on the fresh test set. A separate finite, attributed technical catalog now supplies source-backed demo answers and abstains on weak matches. That lookup behavior does not satisfy or replace the model-quality goal above.
