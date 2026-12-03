# Technical v3: answer-focused training and source-backed demo

Date: 2026-12-03. RTX 3050; medium 13.9M model.

## Validation failure review

The prior validation outputs contained malformed API names/words, refusals on answerable references and long repetitive fragments. The review used v2 validation only; see validation_failure_review.json. New data uses short answers, focused reference lines and fewer refusal examples. This is a controlled follow-up, not a claim that more epochs solve the model limitations.

## Data and frozen evaluation

Training: 754 augmented examples from 91 distinct authored facts across 26 source groups. Refusals: 26/754 (3.4%). Augmentation does not create independent factual labels. New validation contains 15 examples on statistics/heapq/random pages; fresh test contains 20 examples on fractions/zipfile/tempfile/uuid pages, with 16 answerable and four unanswerable. Those pages were absent from v2 and v3 training, and v2 validation/test sources were excluded from v3 training.

All checkpoint/decoding choices were frozen using validation before either model was evaluated on the fresh test set; validation_frozen.json records the selection. Fresh test results were not used to retry training. The small synthetic test is not expert annotation or broad technical coverage.

## Bounded training and temperatures

Initialized from the v2 full-SFT best checkpoint. Seed 73, BF16, batch one, accumulation four, LR 1e-4 to 1e-6, warmup 16, and 256 microbatches per bounded epoch. The eight-epoch maximum stopped at epoch 5 with patience three; best epoch 2. Each bounded epoch visits 256 of 754 shuffled examples, not a full dataset pass. Five epochs completed 320 optimizer updates; the selected epoch-two snapshot completed 128.

Sampled training GPU temperature: 41-47 C; evaluation: 45-47 C. Four CPU threads, 35% PyTorch memory allocation cap and 100-ms batch pacing remained enabled. Pause/resume/stop thresholds were 62/52/72 C. Sampling can miss peaks and CPU temperature was not measured.

## Fresh held-out model results

| Model | Answer perplexity | Answerable exact match | Answerable F1 | Exact refusal | Overall F1 |
|---|---:|---:|---:|---:|---:|
| v2_baseline | 245.15 | 0.000 | 0.000 | 0.000 | 0.056 |
| v3 | 59.68 | 0.000 | 0.000 | 0.000 | 0.138 |

The v3 checkpoint was validation-selected, but generated technical answers remain unreliable. All 16 answerable fresh examples failed exact match and answerable F1 was zero. The overall F1 gain comes from refusal wording. Teacher-forced perplexity improved; useful answer generation did not. Publication labels the checkpoint experimental and does not promote it as a reliable assistant.

## Source-backed demo

The playground now enables the finite technical catalog option when available. `use_technical_retrieval: true` on native generate/chat/stream routes returns an authored catalog answer with an official source URL. Weak matches receive an explicit catalog abstention, not an unsupported generated fallback. Uncheck the option to inspect model generation. Existing legacy TechQA API lookup remains a separate option for API clients.

Catalog diagnostics: 91/91 canonical questions resolved to the indexed fact; 0/8 synthetic unsupported queries were accepted. These are closed-catalog lookup diagnostics, not model accuracy, unseen retrieval accuracy or calibrated confidence. The 0.8 coverage gate is a lexical heuristic.

Real loopback HTTP checks verified a JSON-parsing answer with source, unsupported-query abstention and streaming completion using CPU serving. See demo_http_validation.json. The frontend production build passed; focused tests are in tests.xml.

## Research checkpoint and reproduction

Best local weights: `experiments/technical_v3_full/best_checkpoint.pt`. Full training snapshot: `experiments/technical_v3_full/minigpt-medium_sft_checkpoint.pt`. The model card is [here](../../../docs/technical_v3_model_card.md). Hub publication evidence is recorded separately in huggingface_upload.json after successful upload.

```powershell
python -m data.prepare_technical_v3
python -m training.sft data/processed/technical_v3/train.jsonl tokenizer/tokenizer.json experiments/technical_v2_full/best_checkpoint.pt --validation-dataset data/processed/technical_v3/validation.jsonl --model-config configs/medium.yaml --sft-config configs/technical_v3_sft.yaml --max-steps 256 --output-dir experiments/technical_v3_full
python -m evaluation.evaluate_technical_v3
python -m evaluation.report_technical_v3
```

Use fresh output directories for repeat training. Temperature logs and source HTML remain local; source/data hashes, run configs and evaluation outputs are tracked.

## Verified Hugging Face publication

Published at [Dhanushkumaramk/minigpt-techqa technical-v3](https://huggingface.co/Dhanushkumaramk/minigpt-techqa/tree/main/technical-v3). Hub commit: `9cf99daacec9facfcc516d4af0424366fe1a5d06`. Downloaded remote weights matched the local SHA256; safetensors also passed exact-logit roundtrip checks. See huggingface_upload.json and release_manifest.json.
