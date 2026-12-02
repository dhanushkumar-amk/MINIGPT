# Repetitive Generation Investigation

## Finding

The repetition is primarily a model and training-data quality problem, not a defect in the sampling loop or prompt-loss mask. The playground's active checkpoint is `experiments/assistant_sft_ai_focused/minigpt-medium_sft_checkpoint.pt`; `/model` confirmed this when the investigation was performed.

## Evidence

- The focused SFT file has 87 rows but only 57 distinct prompts. The prompt `what is ai` occurs 31 times and its focused answer occurs 30 times.
- With the SFT runner's seed 42 split, 24 of 70 training rows and 7 of 17 validation rows use that exact prompt. The same prompt appears on both sides of the split, so the validation loss of 2.17 after epoch 10 is not evidence of broad instruction-following ability.
- With TechQA, the test report for the 13.9M TinyStories-pretrained model after three SFT epochs reports a mean repeated-word ratio of 0.717 and mean repeated-trigram rate of 0.405 over 61 held-out examples. The outputs include loops such as `The SSS SS S...`.
- A controlled playground request for the unrelated WebSphere question, with retrieval disabled, returned an AI definition at temperature 0 and an AI description at temperature 0.8. Increasing repetition penalty from 1.0 to 1.2 did not change the learned topic. This points to a narrow learned response, rather than a sampling setting, as the cause of the irrelevant answer.
- Code inspection found that SFT shifts targets by one token and masks exactly the prompt target positions; response and EOS positions remain trained. Temperature, top-k/top-p, and repetition penalty are applied in the decoder. No off-by-one masking or obvious sampling defect was found.

## Cause

The active checkpoint was intentionally fine-tuned on an oversampled AI definition dataset. The model also has only 13.9M parameters and was pretrained on TinyStories, not technical documentation. The TechQA SFT set is small, uses a tokenizer trained on stories, and constrains long questions and documentation to the model's 256-token context. These limits explain why fine-tuning lowers loss without producing reliable technical answers.

## Practical result

For a matching question, the playground's optional TechQA retrieval now returns the source answer directly and displays its record. For unmatched prompts, the active checkpoint may still give an irrelevant or repetitive response. Tuning sampling can change wording but cannot supply knowledge missing from the model. The subsequent checklist items for technical pretraining, balanced unique SFT data, retrieval evaluation, and sampling benchmarks remain the work needed to improve quality.
