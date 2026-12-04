# MiniGPT QA recovery: 31M Wikipedia foundation

**Local experimental checkpoint. General answers remain unreliable.**

This is the custom MiniGPT, continued from existing weights through 31,000,000
Wikipedia-derived training targets, then adapted with complete short QA examples
and training-only Wikipedia replay. It is not a new model trained from random
initialization or a new Hugging Face release.

| Property | Value |
|---|---|
| Parameters | 13,891,584; all updated during full SFT |
| Architecture | Decoder-only, six pre-LayerNorm blocks, width 384 |
| Attention | Six heads, six KV heads, head dimension 64 |
| Feed-forward | 384 → 1,536 → 384, GELU |
| Positions / normalization | Learned positions / LayerNorm |
| Vocabulary / context | 8,192 byte-level BPE tokens / 256 tokens |
| Output weights | Tied to token embeddings |
| Dropout | 0.1 during training; disabled in evaluation |
| Training / local serving | CUDA BF16 mixed precision / CPU FP32 |
| Selected checkpoint | `experiments/qa_recovery_31m/replay_every_4/best.pt` |
| SHA256 | `8c8f532528c5940498fe54b5165d09014fae07cb9df0df7b68f0655a7d59c3da` |

Exact dimensions and weight shapes are in the
[model specification](model_specification.md). Parameter count and vocabulary
remain fixed while training changes their weights.

## Training and selection

The raw Wikipedia lineage has five stages: 1M, +5M, +5M, +10M, +10M targets.
The last stage uses 1,237 new selected article titles and excludes all 2,997
earlier selected titles. Fixed validation/test streams are repeated diagnostics,
not fresh independent tests. Historical semantic overlap is not fully audited.

QA training contains 7,381 complete examples: ARC science multiple-choice, Dolly
general/open QA, short reviewed English OASST root replies, and existing authored
technical/conversation seeds. Records contain repetitions and paraphrases; they
are not 7,381 independent technical facts. All full examples fit the context.

Four final QA epochs score **956,612 answer targets** and **472,064 Wikipedia
replay targets**, separately from the 31M raw quota. QA prompts are masked from
the loss. One full 256-target Wikipedia sequence follows every four QA batches.
Settings: batch four, accumulation four, seed 131, AdamW, peak LR 1e-4, 32-update
warmup and cosine decay to 1e-6. Final QA training-loop time totals 1,285.71
seconds, excluding validation, preparation and final test evaluation.

The replay interval was chosen by the earlier two-candidate validation pilot.
Per-epoch selection checks QA validation loss and Wikipedia retention. A
predeclared validation-only comparison then selected this 31M QA branch over the
21M QA branch. Final test answers and semantic-review labels do not select it.

## Measured results

| Diagnostic | Result | Interpretation |
|---|---:|---|
| QA validation loss | 4.2240 → 2.5549 | Answer-only teacher-forced loss |
| Wikipedia validation perplexity after QA | 16.24 → 17.85 | Some forgetting remains |
| Known trained prompts | 12/13 exact | Memorization/regression checks |
| Held-out public direct QA | 0/28 exact | Small repeated diagnostic; strict text match |
| Repeated authored concept checks | 0/8 exact | Previously used diagnostic questions |
| Science free generation | 1/40 exact | Multiple-choice prompts, complete option-text targets |
| Science option ranking | 8/39 correct | Conditional-NLL ranking; not open QA accuracy |
| Manual review of public/authored outputs | 20/20 incorrect or irrelevant | Assistant review against supplied references, not independent expert grading |

Lower loss and success on greetings do not establish broad factual knowledge or
reasoning. Actual generations remain repetitive or unrelated on new questions.
The report preserves examples of these failures alongside successful known
prompts. No production or general technical accuracy claim is supported.

## Use and limitations

Use this checkpoint for learning about small-model training, forgetting,
validation and serving. Verify every generated factual answer. The context is
short, training is limited, source answers may contain errors, and safety,
multilingual performance and long conversations are not established.

The playground defaults to model generation and greedy decoding. QA-aware native
and OpenAI-compatible chat routes now use the same prompt template as training.
The optional 91-fact technical catalog performs separate attributed lookup;
catalog results are not neural-model accuracy.

Weights and raw data remain local and ignored by Git. Source licenses and
attribution are recorded in [DATA_SOURCES.md](../DATA_SOURCES.md); this local
experiment does not make a new blanket license grant for a weight release.

- [QA methodology and reproduction](qa_recovery.md)
- [Raw 31M continuation](wikipedia_31m.md)
- [Full QA benchmark and semantic review](../evaluation/results/qa_recovery_31m/report.md)
- [Frozen serving choice and live verification](../evaluation/results/qa_serving/report.md)
- [Run the playground locally](local_qa_playground.md)
