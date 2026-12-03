# Why answers did not improve: training diagnosis

The principal problem is the training strategy and success criterion. The project
first fine-tuned a small set of direct answers, then updated all model weights on
21M Wikipedia-only targets without QA replay or a final instruction-tuning stage.
Wikipedia token prediction improved while previously learned answering behavior
was lost. Lower encyclopedia perplexity is not evidence of better technical QA.

No additional training or checkpoint switch was performed during this audit.

## Confirmed findings

### 1. Previously learned answers were forgotten

The refined direct-answer checkpoint matched 13/13 trained-prompt checks before
Wikipedia continuation. After the first 1M raw-text targets, that became 0/13 and
stayed there. Conditional loss on the same correct QA answers increased throughout
the raw-text stages. This is consistent with catastrophic forgetting, not simply
an exact-match scorer rejecting equivalent correct wording.

| Wikipedia targets | Wikipedia validation perplexity | Known QA exact matches | Correct-answer loss |
|---:|---:|---:|---:|
| 0 | 1391.03 | 13/13 | 0.0050 |
| 1M | 51.55 | 0/13 | 0.9794 |
| 6M | 29.86 | 0/13 | 1.9644 |
| 11M | 24.16 | 0/13 | 2.4671 |
| 21M | 18.79 | 0/13 | 2.9624 |

These are small, previously trained QA probes, not a broad technical accuracy
benchmark. Evidence: [stage trace](stage_trace.json), derived from the before/after
records under [1M](../wikitext_1m/run.json), [6M](../wikitext_5m/run.json),
[11M](../wikitext_11m/run.json) and [21M](../wikitext_21m/run.json).

### 2. The continuation contained no direct QA supervision

The four raw token streams have zero `<user>` and zero `<assistant>` tokens.
They contain paragraph BOS/EOS boundaries and encyclopedia text. The runner trains
on all next-token positions and mixes no instruction examples into the quota.
It initializes from the QA checkpoint, then updates every model parameter using
only that new text objective. It never performs final QA adaptation.

Evidence: [corpus marker counts](corpus_checks.json),
[corpus preparation](../../../data/prepare_wikitext_pilot.py) and
[continuation runner](../../../training/wikitext_pilot.py).

The raw-text branch also receives chat prompts it was not trained to answer.
The playground's completion mode avoids those chat markers, but its actual
completion outputs still repeat or become nonsensical. Prompt formatting alone
does not restore the lost behavior.

### 3. The earlier QA stage was too narrow to establish general answering

Its 1,125 records included repeated prompts and conversation weighting. Training
covered 92 new technical facts plus 91 previously trained catalog facts and five
conversation intents. The 13/13 result measured known prompts. The refined model
still had 0/8 exact matches on the new dataset's unseen-concept diagnostics and
7/12 exact matches on held-out phrasings of seen facts.

There was no demonstrated general technical assistant before Wikipedia training.
The fix cannot be just to restore a few memorized greetings and definitions.
Evidence: [direct-answer data manifest](../general_technical_refined/data_manifest.json)
and [refinement summary](../general_technical_refined/summary.json).

### 4. The playground serves 11M, while the latest saved model is 21M

The live `/model` response identifies
`experiments/wikitext_11m/minigpt-medium_wikipedia_11m.pt`. The newest completed
checkpoint is `experiments/wikitext_21m/minigpt-medium_wikipedia_21m.pt`.
The 21M run deliberately did not change serving. This explains why its later
text-loss gains are not visible in the playground; it does not explain away the
answering problem because the independently evaluated 21M model also fails QA.
Evidence: [live serving identity and generation checks](generation_checks.json).

### 5. Greedy decoding amplifies repetition; changing it does not supply knowledge

On two fixed 21M prompts, greedy decoding repeated phrases. Repetition penalty
1.2 removed repeated trigrams in these samples, and one seeded temperature/top-p
setting also avoided exact phrase loops. Their actual text remained unrelated to
the question or nonsensical. These are decoding sanity checks, not an optimized
decoding recipe or measured semantic accuracy.

Evidence: [settings, outputs and repetition diagnostics](decoding_checks.json).

## Bugs investigated without a reproduced discrepancy

The 21M model was checked on CPU FP32 using three prompts and up to 32 generated
tokens. Native tuple KV caching and the preallocated cache used by the scheduler
both produced exactly the same greedy token IDs as uncached generation. Cached
prefill logits matched the direct forward logits with maximum absolute error zero
in these checks. This does not prove every cache/concurrency path correct, but
there is no reproduced cache discrepancy accounting for the observed bad outputs.

The SFT label construction shifts targets by one position and masks prompt-target
positions, leaving the first answer token supervised. The earlier low answer loss
and successful known-prompt generation are further evidence that the training
pipeline did update weights and learn those examples. No label-shift fix is
justified by this audit.

Evidence: [cache checks](generation_checks.json) and
[SFT dataset implementation](../../../data/sft_dataset.py).

## Limits and guidance mistakes

The 13.9M parameters, 256-token context and story-trained 8,192-token vocabulary
constrain capacity and token efficiency. This audit does not isolate their causal
contributions, so changing architecture or buying faster hardware cannot be
presented as a proven fix.

The proposed 50M token goal was an experimental budget, not an empirically justified
answer-quality target. Continuing to emphasize Wikipedia volume after observing
QA forgetting was the wrong guidance for the user's goal of useful answers.
Successful infrastructure checks and lower teacher-forced loss should not have
been treated as evidence of a capable assistant.

## Correct next experiment

1. Preserve the Wikipedia and earlier QA checkpoints. Start a separate branch of
   training from the 21M text model; keep the earlier QA model as a comparison.
2. Prepare a substantially broader, checked direct-question/answer dataset using
   the same chat template as serving. Split related questions by concept/source
   before creating paraphrases. Keep validation and final test separate.
3. Perform instruction/QA fine-tuning after text pretraining. Use a measured mixture
   of QA and text replay, or another tested retention method, to control forgetting.
   The correct mixture must be selected on validation data rather than assumed.
4. Evaluate free-running answers to unseen questions, repetition and abstention,
   alongside Wikipedia loss. Include semantic review; strict exact match alone is
   insufficient. Trained-prompt smoke checks remain separate.
5. Select and serve a checkpoint based on those results. Adjust decoding only after
   the model demonstrates useful answering behavior. A faster GPU changes training
   time; it does not repair this data/objective mismatch.

This is a proposed corrective experiment, not a claim that general QA is solved.
