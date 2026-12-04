# Data Sources and Licenses

This register records planned sources. Confirm the license and terms for the exact dataset version/configuration before use; dataset terms can differ by configuration and can change over time. Record the source revision, license URL or identifier, access date, and attribution alongside each downloaded dataset.

| Source | Planned use | License / terms status | Notes |
|---|---|---|---|
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | Initial pretraining and pipeline experiments | CDLA Sharing 1.0 (`cdla-sharing-1.0`), as listed on the dataset card; review its sharing and attribution conditions before redistribution. | Downloaded 2026-12-01 with Hugging Face Datasets. Saved training split (2,119,719 rows) to `data/raw/tinystories/` and validation split (21,990 rows) to `data/raw/tinystories_validation/`. Dataset card currently describes English text and a `text` column. Processed splits saved under `data/processed/tinystories/dataset/` using seed 42: train 1,619,323; validation 89,962; test 89,963. Cleaning removed 230 empty rows and 320,241 exact duplicates/overlaps. Counts are in `data/processed/tinystories/statistics.json`. |
| [NVIDIA TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval) | Technical-document continued pretraining, technical-support SFT and held-out evaluation | Apache-2.0, as declared by the dataset card; source questions and documentation originate from IBM TechQA, so retain attribution and review source terms before redistribution. | Downloaded 2026-12-01 with Hugging Face Datasets. Raw JSON: `data/raw/techqa/train.json`. QA split uses seed 42: train 481, validation 60, test 61 from 602 eligible examples. SFT prompts cap at 190 tokenizer tokens. Continued-pretraining text extracts source documentation, keeps documents from QA validation/test out of training, and mixes 1,500 TinyStories replay documents. Technical test perplexity improved from 1,685.8 to 337.7 after continuation; answer generation remained poor. See [`evaluation/technical_continuation_report.md`](evaluation/technical_continuation_report.md); detailed local artifacts are in ignored `experiments/technical_continuation/`. |
| [WikiText](https://huggingface.co/datasets/Salesforce/wikitext) | Optional language-modeling experiments | Verify the dataset card and source text terms for the selected configuration and revision. | Optional source; not selected or downloaded. |
| Public-domain books | Optional text experiments | Check public-domain status in the relevant jurisdiction and verify source edition and hosting terms. | Record title, author, edition, source, and status for each work. |
| Domain-specific text | Optional experiments | Depends on the source and permissions for the particular collection. | Obtain and record permission or applicable license before use. |
| Project-authored instruction examples | Supervised fine-tuning | Original examples created for this project. | `data/instructions_seed.jsonl`, `data/instructions_ai_prepared.jsonl`, and `data/instructions_ai_focused_prepared.jsonl`. The focused file repeats the “what is ai” prompt for a narrow demonstration; it is not a general assistant dataset. |

## Dataset intake record

For every dataset added, record:

- Dataset name and source URL
- Publisher or author
- Dataset version, revision, and configuration
- Download date
- License identifier and license URL, or a note describing the verified terms
- Required attribution and redistribution conditions
- Preprocessing steps and local file locations
- Train, validation, and test split method and random seed

Do not infer that a dataset is MIT-licensed because the MiniGPT source code is planned to use the MIT license.



## Technical v2 adaptation corpus (2026-12-03)

`data.prepare_technical_v2` collects 20 primary documentation pages: 16 Python 3.11
library pages and four PostgreSQL 18 tutorial pages. Python documentation is covered
by the [PSF License Agreement](https://docs.python.org/3.11/license.html), with the
separate code-example terms described there; PostgreSQL documentation is covered
by its [PostgreSQL License](https://www.postgresql.org/about/licence/). Original HTML,
source notices and generated document text remain in ignored local data directories.
Source URLs, source-page split assignments, access date and content hashes are
recorded in `data/processed/technical_v2/statistics.json` and copied into the tracked
training report's data manifest. Downloads are normalized to text for training;
the source pages themselves are not committed.

`data/technical_seed.py` contains 60 project-authored concise factual Q&A examples
with primary-source references. Context variants and unanswerable examples expand
these into source-grouped instruction splits: 207 training, 15 validation, 20 test.
Training includes 64 short examples from the original TechQA training split.
New validation/test source pages are excluded from continued pretraining and SFT.
General-text replay uses 128 TinyStories training documents, alongside 32 documents
from the existing leakage-aware technical training partition. The QA set is small
and synthetic, with no claim of independent expert annotation or broad coverage.

## Technical v3 follow-up (2026-12-03)

`data/technical_v3_seed.py` adds short project-authored Python API questions tied to
20 additional Python 3.11 documentation pages. Thirteen new training groups join
13 retained v2 training groups. New validation pages are statistics, heapq and random;
new final test pages are fractions, zipfile, tempfile and uuid. Neither fresh set
was included in v2 or v3 training. Existing v2 validation/test groups were excluded
from the new training collection. No new raw-document pretraining was performed
in this cycle; adaptation starts from the v2 full-SFT best checkpoint.

The 754 augmented training examples represent 91 distinct authored factual pairs,
not 754 independent annotations. Training has 26 refusal examples (3.4%); validation
has 15 examples and fresh test has 20. Prompt/reference variants are source-grouped.
The train-only attributed demo catalog is `data/technical_catalog.json` and contains
those same 91 factual pairs. It excludes all held-out source groups. Generated source
manifests retain URLs and hashes under `evaluation/results/technical_v3/`.

Python documentation source terms and local raw-copy treatment are as above. The
finite catalog is an authored question/answer collection with official reference
links; it does not contain downloaded source pages. Its closed-catalog lookup
checks do not measure the language model's generated-answer accuracy.

## Direct-answer technical follow-up

`data/general_technical_seed.py` contains 104 project-authored educational technical
fact pairs and five conversational intents. These examples are synthetic seed data,
not an independently annotated benchmark. Eight new concepts are withheld for a
small final test; four are validation-only. The remaining 92 concepts provide 552
training prompt variants. Reformatting the previously trained 91 catalog facts
adds 273 direct-answer examples, retaining their existing provenance and terms.
Conversation examples are explicitly repeated for weighting, giving 300 records
but only five intents. Total training size is 1,125 records, not 1,125 independent
facts. No supplied reference passages are included in these prompts.

Validation includes 92 seen-concept paraphrases, five seen-intent paraphrases and
four unseen concepts. Results on seen concepts must not be described as unseen
knowledge accuracy. The eight concept IDs held out by the new preparation script
may still have related information in the model's historical pretraining; no
global semantic contamination audit is claimed. Preparation records source and
split hashes. Wikipedia/SQuAD preparation and a downloaded Dolly candidate set
were not used in this training run.

## WikiText-103 one-million-token pilot

The separate Wikipedia-text continuation uses `Salesforce/wikitext`, configuration
`wikitext-103-raw-v1`, pinned revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
The [dataset card](https://huggingface.co/datasets/Salesforce/wikitext) describes its
Wikipedia source and lists CC BY-SA 3.0 and GFDL license tags. Keep attribution and
the applicable source terms with any redistributed material. Raw text, token
streams and weight checkpoints remain local and are not committed to Git.

The training sample selects 2,867 paragraphs from 265 articles and contains exactly
1,000,000 supervised next-token positions, including boundary tokens. Selected
validation/test samples have 32,768 targets each. Their article titles and exact
normalized paragraph hashes are excluded from train. Source partitions, selection
row indices, titles, hashes and tokenizer identity are recorded in
`evaluation/results/wikitext_1m/data_manifest.json`. This is a small WikiText sample,
not a full Wikipedia dump or a new QA annotation collection. Its before/after
perplexity and trained-answer regression checks measure different behaviors.

## Five-million-token Wikipedia continuation

The next stage uses the same pinned WikiText-103 raw source and tokenizer, starting
from the completed 1M Wikipedia checkpoint. It adds exactly 5,000,000 training
targets from 14,501 paragraphs and 743 articles, for 6,000,000 Wikipedia targets in
this experiment chain. All 265 articles selected for the first stage are excluded
from this stage, yielding 1,008 distinct training article titles across the chain.
This is not a claim of independent facts, uniform Wikipedia sampling or absence
of overlap with all historical model training.

Validation/test streams are identical to the first stage, and their selected
article titles and exact paragraph hashes are excluded from the new training
sample. They are repeated diagnostic evaluations, not fresh untouched test sets.
`evaluation/results/wikitext_5m/data_manifest.json` records source revision, prior
manifest hash, excluded article count, stream hashes and source selection indices.
Source terms and local treatment of raw text/weights remain as described above.

## Continuation to 11 million Wikipedia targets

A third stage adds 5,000,000 targets from 14,413 paragraphs and 713 new articles,
starting from the 6M cumulative checkpoint. Both previous selection manifests
are supplied for exclusion, protecting all 1,008 earlier training article titles
and their exact normalized paragraph hashes. The chain now covers 1,721 distinct
training article titles and 11,000,000 Wikipedia target positions; these counts
are not independent facts or a claim of complete article coverage.

The fixed validation/test token streams and source revision remain unchanged.
`evaluation/results/wikitext_11m/data_manifest.json` records the two ancestor
manifest hashes, excluded article count and new selection. The article sample is
buffer-shuffled, not uniformly sampled from all Wikipedia, and historical semantic
overlap is not audited. Source terms and local treatment of raw text/weights are
the same as the previous stages.

## Continuation to 21 million Wikipedia targets

The fourth stage adds 10,000,000 targets from 28,241 paragraphs and 1,276 new
articles, initializing from the 11M cumulative checkpoint. All three ancestor
selection manifests are supplied for exclusion, protecting 1,721 earlier training
article titles and their normalized exact paragraph hashes. The chain has 2,997
distinct selected training article titles and 21,000,000 Wikipedia target positions.
Those counts do not mean complete article coverage or independent factual annotations.

Source revision, tokenizer and validation/test streams remain unchanged. The latter
are repeated diagnostic samples, not fresh untouched benchmarks. The manifest at
`evaluation/results/wikitext_21m/data_manifest.json` records all three ancestor
hashes and the new selection. Historical semantic overlap is not audited, and
source terms and local treatment of raw text/weights remain as described above.

## QA recovery with public answers and Wikipedia replay

The bounded QA pilot combines complete short examples from pinned sources:
OpenAssistant OASST1 (`fdf72ae0827c1cda404aff25b6603abec9e3399b`, Apache 2.0),
AI2 ARC (`210d026faf9955653af8916fad021475a3f00453`, CC BY-SA 4.0), and Databricks
Dolly (`bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`, CC BY-SA 3.0), plus the earlier
authored technical seeds and catalog examples. Public-source review/answer keys
are not an independent expert verification of every example. One identified
incorrect Dolly SQL answer was excluded; full answer text is retained or the
example is rejected for exceeding the 256-token context, rather than truncated.

The prepared training set has 3,211 ARC science multiple-choice records, 2,583
Dolly direct QA, 462 OASST root-question/answer pairs and 1,125 authored/weighted
records. These are not all unique facts or all computing questions. ARC choice
tasks are evaluated separately from open QA. Official source partitions/root
conversation groups and normalized question families are protected across splits;
global semantic/pretraining overlap is not fully audited. Raw text and public
source-message user IDs remain local and ignored by Git.

The pilot's Wikipedia replay uses only the 21M training token stream. The final
post-continuation QA run uses the new 31M stage's training stream. Their repeated positions
are logged separately and are not counted as new unique Wikipedia data in the
additional 10M raw-text stage. This QA branch is preserved separately from the
subsequent 31M raw-pretraining branch, preventing another silent overwrite of
the recovered QA model. See [QA methodology](docs/qa_recovery.md).

## Continuation to 31 million Wikipedia targets

The next raw-text sample adds 10,000,000 targets from 28,832 paragraphs and 1,237
articles, initialized from the raw 21M model. All four ancestor manifests are
provided for exclusion, protecting 2,997 prior selected training article titles
and their normalized paragraph hashes. The five-stage lineage contains 4,234
distinct selected article titles and 31,000,000 raw Wikipedia target positions.
Article selections can be partial and these counts do not measure independent
facts. The WikiText revision, tokenizer, source terms and fixed validation/test
streams remain unchanged. QA/replay targets are separate from this raw-text quota.
See [the 31M stage guide](docs/wikipedia_31m.md).
