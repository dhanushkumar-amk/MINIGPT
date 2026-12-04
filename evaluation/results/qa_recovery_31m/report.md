# QA recovery with Wikipedia replay: measured results

This bounded full-SFT stage evaluates 1 replay candidate(s) starting from the 31,000,000-target Wikipedia model. It does not establish a generally reliable technical assistant.

## Data and selection

Training contains 7,381 records: 3,211 ARC science multiple-choice, 2,583 short Dolly direct answers, 462 short reviewed OASST answers and 1,125 authored/weighted legacy records. The latter contain repetitions and paraphrases. The public annotations were not all independently expert-verified.
Full examples fit 256 tokens. External question families are separated, but global semantic independence and historical contamination are not fully audited. Science-choice tasks, open QA and known-prompt checks are distinct.
Selected candidate: **replay_every_4**. Retention eligibility: **True**.
Per-epoch checkpoints use QA validation loss with a Wikipedia retention penalty. Replay mixture selection then uses free-running validation overlap/repetition and retention bounds before final test evaluation. The earlier likelihood-only candidate comparison is preserved separately.

![Validation loss and Wikipedia retention](training_comparison.png)

| Candidate | Epoch | QA validation loss | Wiki PPL | QA targets | Replay targets | Training seconds |
|---|---:|---:|---:|---:|---:|---:|
| replay_every_4 | 1 | 2.7797 | 20.02 | 239,153 | 118,016 | 321.36 |
| replay_every_4 | 2 | 2.6430 | 18.96 | 239,153 | 118,016 | 321.25 |
| replay_every_4 | 3 | 2.5650 | 18.13 | 239,153 | 118,016 | 320.51 |
| replay_every_4 | 4 | 2.5549 | 17.85 | 239,153 | 118,016 | 322.60 |

QA loss is answer-only; replay uses full next-token targets. The measured target mixture differs from the batch interval. These QA/replay targets are separate from the requested additional 10M raw-text continuation.

## Frozen test diagnostics

Exact match is strict text agreement; F1 is lexical overlap. Repetition is repeated word-trigram rate. None is a substitute for semantic correctness. The same frozen small groups are compared across all three models.

![Lexical overlap by diagnostic group](answer_comparison.png)

| Model | Group | Examples | Exact match | F1 | Repetition |
|---|---|---:|---:|---:|---:|
| wiki_source | known_prompt_checks | 13 | 0.0% | 0.037 | 0.329 |
| wiki_source | science_multiple_choice_generation | 40 | 0.0% | 0.040 | 0.373 |
| wiki_source | public_direct_qa | 28 | 0.0% | 0.069 | 0.301 |
| wiki_source | authored_repeated_holdout_diagnostics | 8 | 0.0% | 0.037 | 0.247 |
| earlier_narrow_qa | known_prompt_checks | 13 | 100.0% | 1.000 | 0.000 |
| earlier_narrow_qa | science_multiple_choice_generation | 40 | 0.0% | 0.000 | 0.000 |
| earlier_narrow_qa | public_direct_qa | 28 | 0.0% | 0.025 | 0.000 |
| earlier_narrow_qa | authored_repeated_holdout_diagnostics | 8 | 0.0% | 0.146 | 0.000 |
| selected_qa | known_prompt_checks | 13 | 92.3% | 0.997 | 0.000 |
| selected_qa | science_multiple_choice_generation | 40 | 2.5% | 0.090 | 0.149 |
| selected_qa | public_direct_qa | 28 | 0.0% | 0.074 | 0.356 |
| selected_qa | authored_repeated_holdout_diagnostics | 8 | 0.0% | 0.128 | 0.004 |

### Science-choice ranking

Ranking is the lowest mean conditional NLL across complete options, including EOS. This is not free-generation or open technical QA accuracy; options exceeding the context are excluded.

| Model | Eligible examples | Choice-ranking accuracy |
|---|---:|---:|
| wiki_source | 39 | 20.5% |
| earlier_narrow_qa | 39 | 12.8% |
| selected_qa | 39 | 20.5% |

## Semantic review

Small manual review against supplied reference; no claim of independent subject-matter expertise.

| Source group | Question | Judgment | Reason |
|---|---|---|---|
| public_direct_qa | Who was the first person to have more than 100 million likes on Facebook? | incorrect_or_irrelevant | Does not identify Shakira; repeats first-year phrases and nonsensical dates. |
| public_direct_qa | What is the difference between an adverb and adjective? | incorrect_or_irrelevant | Discusses data/programming instead of adjective versus adverb functions. |
| public_direct_qa | What is the loudest animal on Earth? | incorrect_or_irrelevant | Does not identify the sperm whale; repeats unrelated Sun/popularity text. |
| public_direct_qa | Alfred White was a famous author under which name | incorrect_or_irrelevant | Does not identify James Herriot; unrelated programming-language text. |
| public_direct_qa | What is the difference between NumPy and pandas? | incorrect_or_irrelevant | Does not distinguish NumPy numerical operations from pandas data analysis; repeats Python and adds an unrelated collection claim. |
| public_direct_qa | What decade is the Great Gatsby set in, and what is the nickname for that time period? | incorrect_or_irrelevant | Does not give the 1920s or Roaring Twenties; repetitive Great/German text. |
| public_direct_qa | In the series A Song of Ice and Fire, who is the founder of House Seaworth? | incorrect_or_irrelevant | Does not identify Davos Seaworth; repeats Service. |
| public_direct_qa | Karl Lienstater discovered which medical breakthrough in 1901 | incorrect_or_irrelevant | Does not identify ABO blood groups; unrelated geography and dates. |
| public_direct_qa | What is the difference between it's and its? | incorrect_or_irrelevant | Does not explain contraction versus possession; repetitive world/popularity text. |
| public_direct_qa | What’s your favorite color? | incorrect_or_irrelevant | Does not answer the preference question or explain lacking a preference; repeats language-model identity text. |
| public_direct_qa | Name four colleges in the Boston area. | incorrect_or_irrelevant | Names none of the requested Boston colleges; repeats Constitution. |
| public_direct_qa | What continent is Peru a part of? | incorrect_or_irrelevant | Discusses Python instead of identifying South America. |
| authored_repeated_holdout_diagnostics | What is authorization? | incorrect_or_irrelevant | Does not explain permission to perform actions; unrelated language-model/server claim. |
| authored_repeated_holdout_diagnostics | What is a batch in machine learning? | incorrect_or_irrelevant | Does not describe a group of examples processed together; unrelated program/process-memory text. |
| authored_repeated_holdout_diagnostics | What is an embedding? | incorrect_or_irrelevant | Does not describe a numerical vector representation; incoherent program/storage text. |
| authored_repeated_holdout_diagnostics | What is a foreign key? | incorrect_or_irrelevant | Confuses foreign and primary keys and gives an unrelated server claim. |
| authored_repeated_holdout_diagnostics | What is an integration test? | incorrect_or_irrelevant | Describes an index/unit of execution instead of checking interacting components. |
| authored_repeated_holdout_diagnostics | What is an interpreter? | incorrect_or_irrelevant | Does not describe runtime instruction execution; unrelated system/digits text. |
| authored_repeated_holdout_diagnostics | What is an SSD? | incorrect_or_irrelevant | Does not describe persistent flash storage; unrelated SQL/operating-system text. |
| authored_repeated_holdout_diagnostics | What is UDP? | incorrect_or_irrelevant | Describes process resources/address space instead of UDP datagrams and delivery/ordering guarantees. |

## Limits, artifacts and next stage

Sampled GPU temperatures: 53-57 C over 697 readings. CPU temperature is unmeasured; samples can miss peaks.
Largest interval between thermal readings within a stage: 2.58 seconds. Recorded training durations include elapsed time inside the loop; long gaps are retained, not removed to improve throughput. The logs alone do not establish the cause of a long gap.
The guard pauses at 62 C, resumes at 52 C and stops at 72 C or telemetry failure. All checkpoints and the existing serving weights remain preserved.
This final QA adaptation follows the 31M raw-text continuation using the replay recipe selected by the earlier validation-only pilot. All earlier checkpoints are preserved.
Repeated fixed diagnostics after the predeclared raw continuation and validation-selected QA recipe; not a fresh untouched test.

- [Full generated answers and scores](benchmark.json)
- [Validation-generation comparison](validation_generation.json)
- [Frozen selection](selection_frozen.json) and [test protocol](test_frozen.json)
- [Semantic review with actual outputs](semantic_review.json)
- [Training records](training_runs.json), [data provenance](data_manifest.json), [thermal samples](thermal_samples.csv)
- [Methods and reproduction](../../../docs/qa_recovery.md)
