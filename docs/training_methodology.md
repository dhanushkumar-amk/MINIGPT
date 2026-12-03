# Training and fine-tuning methodology

## Provenance and reproducibility

Start with [DATA_SOURCES.md](../DATA_SOURCES.md). Downloaded source text, prepared
datasets and large checkpoints remain local. Scripts preserve seeds, selected
sample hashes, tokenizer hashes, model/training config snapshots and run IDs.
These records distinguish the narrow AI-definition demo from the TechQA runs.

The byte-level BPE tokenizer has 8,192 tokens and chat delimiters. It was trained
on stories and retained for technical adaptation; this is a vocabulary-efficiency
limitation. The medium baseline has learned positions, LayerNorm, GELU, tied
embeddings and 13.9M parameters. The modern comparison is a separate debug-scale
experiment, not the architecture of the released technical checkpoint.

## Stages

1. Normalize TinyStories text, discard blank and duplicate examples, and form
   seeded train/validation/test splits. Pretraining predicts next tokens with
   token-weighted cross entropy using AdamW, clipping, warmup and cosine decay.
2. Continue story pretraining as recorded in local run manifests. Hardware,
   precision, step budget and sample selection determine each run; the repository
   does not claim a single universal pretraining budget across all experiments.
3. Extract TechQA documentation with held-out QA validation/test documents reserved.
   The completed continuation mixed 377 technical training documents with 1,500
   TinyStories replay documents; validation/test contain 43/60 technical documents.
   The run used BF16 CUDA, 1,805 microbatches, 226 optimizer updates, accumulation
   eight and a 3e-6 peak LR. See the [continuation report](../evaluation/technical_continuation_report.md).
4. Prepare answerable TechQA examples with context, normalize and deduplicate,
   then use a seed-42 80/10/10 split: 481 train, 60 validation, 61 test. Prompts are
   limited to 190 tokens, leaving a small response budget in the 256-token context.
   Documentation and long questions are truncated, and answers may also be cut
   during supervised loss calculation.
5. Compare full SFT with attention-projection LoRA from the same continued base.
   Both use three epochs, batch two, seed 42, BF16, LR 1e-5 to 1e-6, warmup ten,
   weight decay .01 and prompt-loss masking. Full SFT trains 13,891,584 parameters;
   rank-eight/alpha-sixteen LoRA trains 110,592 adapter parameters. This shared LR
   is a controlled comparison, not an independently optimized LoRA recipe.

Full SFT final validation loss was 4.2619 versus LoRA 5.3479. Decoding selection
tested four setting combinations on validation only; it is a small candidate
search, not exhaustive hyperparameter optimization. Both selected temperature
.5, top-k 20, top-p .85 and repetition penalty 1.2 under the overlap-minus-repetition
objective. Neither produced a usable general technical assistant.

## Training controls

Accumulated gradients are normalized by the actual supervised-token count, including
masked targets and incomplete final groups. FP16 uses GradScaler, and skipped
overflow updates do not advance the scheduler. BF16 does not use gradient scaling.
Optimizer-boundary checkpoints include model, optimizer, scheduler, scaler and RNG
states, and are replaced atomically. Exact resume is verified for fixed-order
loaders under CPU FP32 and CUDA FP16/BF16; shuffled/distributed sampler resume is
not implemented. Resuming requires the original schedule budget.

SFT supports patience/min_delta early stopping and saves the best training snapshot
separately from the final snapshot. Best weights are not silently restored. YAML
experiment manifests can automatically launch benchmark/profiling modules and
retain commands, configs and logs. See [training infrastructure verification](../evaluation/training_infrastructure_report.md).

## Interpretation

Technical-document test perplexity improved from 1,685.8 to 337.7 after continuation,
while generated answers got worse on several measures. Document perplexity,
conditional answer perplexity, lexical overlap and semantic correctness measure
different things and must not be combined into one success claim. Small model size,
limited technical data, short context, truncation and story-domain vocabulary remain
major constraints. Retrieval can return useful catalog answers, but its benchmark
uses a training-only index and confidence is a lexical heuristic.
