# Data Sources and Licenses

This register records planned sources. Confirm the license and terms for the exact dataset version/configuration before use; dataset terms can differ by configuration and can change over time. Record the source revision, license URL or identifier, access date, and attribution alongside each downloaded dataset.

| Source | Planned use | License / terms status | Notes |
|---|---|---|---|
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | Initial pretraining and pipeline experiments | Verify the dataset card and underlying content terms for the selected revision before use or redistribution. | Planned initial dataset in `plan.md`; no dataset files are currently included. |
| [WikiText](https://huggingface.co/datasets/Salesforce/wikitext) | Optional language-modeling experiments | Verify the dataset card and source text terms for the selected configuration and revision. | Optional source; not selected or downloaded. |
| Public-domain books | Optional text experiments | Check public-domain status in the relevant jurisdiction and verify source edition and hosting terms. | Record title, author, edition, source, and status for each work. |
| Domain-specific text | Optional experiments | Depends on the source and permissions for the particular collection. | Obtain and record permission or applicable license before use. |
| Instruction datasets | Supervised fine-tuning | Depends on the selected dataset; review its license, terms, and attribution requirements. | No specific instruction dataset has been selected. |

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
