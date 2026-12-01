# Data Sources and Licenses

This register records planned sources. Confirm the license and terms for the exact dataset version/configuration before use; dataset terms can differ by configuration and can change over time. Record the source revision, license URL or identifier, access date, and attribution alongside each downloaded dataset.

| Source | Planned use | License / terms status | Notes |
|---|---|---|---|
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | Initial pretraining and pipeline experiments | CDLA Sharing 1.0 (`cdla-sharing-1.0`), as listed on the dataset card; review its sharing and attribution conditions before redistribution. | Downloaded 2026-12-01 with Hugging Face Datasets. Saved training split (2,119,719 rows) to `data/raw/tinystories/` and validation split (21,990 rows) to `data/raw/tinystories_validation/`. Dataset card currently describes English text and a `text` column. Processed splits saved under `data/processed/tinystories/dataset/` using seed 42: train 1,619,323; validation 89,962; test 89,963. Cleaning removed 230 empty rows and 320,241 exact duplicates/overlaps. Counts are in `data/processed/tinystories/statistics.json`. |
| [NVIDIA TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval) | Technical-support SFT and held-out evaluation | Apache-2.0, as declared by the dataset card; source questions and documentation originate from IBM TechQA, so retain attribution and review source terms before redistribution. | Downloaded 2026-12-01 with Hugging Face Datasets. Raw JSON: `data/raw/techqa/train.json`. Prepared from answerable rows with documentation, normalized and deduplicated; prompt length is capped at 190 tokenizer tokens. Seed 42 split: train 481, validation 60, test 61 from 602 eligible examples. Statistics: `data/processed/techqa/statistics.json`. This is a small RAG benchmark subset; context is included with each question. The 13.9M TinyStories-pretrained model's test generations were highly repetitive, so this run is a pipeline experiment and not a usable technical assistant. Full per-example results: `experiments/techqa_medium_sft_v2/test_generation.json` (ignored by Git). |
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


