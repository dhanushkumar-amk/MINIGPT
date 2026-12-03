---
language:
  - en
tags:
  - pytorch
  - minigpt
  - research
  - experimental
datasets:
  - roneneldan/TinyStories
  - nvidia/TechQA-RAG-Eval
---

# MiniGPT technical v3: experimental short-answer adaptation

This is a **research checkpoint with unreliable generated technical answers**.
It is published for reproducibility, not as a production technical assistant.
The source repository is https://github.com/dhanushkumar-amk/MINIGPT.

## Model and lineage

Custom PyTorch decoder-only GPT: 13,891,584 parameters, six layers, width 384,
six heads, 256-token context, 8,192-token custom byte BPE tokenizer, learned
positions, LayerNorm, GELU and tied output embeddings. It is **not** a Transformers
AutoModel checkpoint. Initial TinyStories training and TechQA continuation/SFT were
followed by technical-v2 adaptation, then this short-answer v3 experiment.

The package contains inference-only FP32 safetensors, custom tokenizer/config,
evaluation aggregates and a manifest. Optimizer, RNG state, credentials and raw
datasets are excluded. The manifest identifies the best epoch, run, source commit
and file hashes. Reloaded safetensors were checked for exact logits on a smoke input.

## Training and data

754 augmented training examples represent 91 independent authored factual pairs
across 26 source groups, with 26 refusal examples (3.4%). Context/question variants
are augmentation, not 754 independent facts. Python and PostgreSQL primary
documentation supplies provenance; concise QA is project-authored and synthetic.
New validation and test groups were excluded from training and the earlier v2
source inventory. Earlier v2 validation/test pages also remain excluded from v3
training. Prompts explicitly provide the relevant reference, so this is an
in-context short-answer task, not unrestricted technical knowledge evaluation.

Seed 73, BF16 CUDA, batch one, accumulation four, peak LR 1e-4, warmup 16,
maximum 256 microbatches per epoch. An eight-epoch maximum stopped after five
epochs with patience three; the best validation-loss checkpoint is epoch two.
Training used four CPU threads, 100-ms pacing and a sampled-temperature pause/stop
guard. These controls reduce workload and do not guarantee hardware temperatures.

## Fresh held-out results

The fresh test contains 20 examples: 16 answerable and four unanswerable across
four new source pages. Checkpoint and decoding choices were frozen using validation
before test generation. Conditional answer perplexity was 59.68 versus 245.15 for
the v2 baseline on the same new prompts. **Answerable exact match and answerable
word-overlap F1 were both zero.** Overall overlap F1 of .1375 is driven by refusal
wording and must not be claimed as useful answer accuracy. Exact refusal rate
was also zero. Lower teacher-forced perplexity did not solve generation quality.

Generations can hallucinate method names, refuse answerable questions, repeat
fragments, or omit the answer. Do not execute generated commands without review.
There are no general assistant, safety, expert correctness or deployment guarantees.

The separate demo's 91/91 canonical catalog lookups are **retrieval results**, not
this model's generated-answer accuracy. That finite catalog returns authored
answers with official source URLs and abstains on weak matches. Eight synthetic
negative queries do not establish calibrated confidence or broad robustness.

## Loading from a Hub snapshot

Clone the source repository and install requirements plus requirements-release.txt:

```python
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer
from inference.generation import generate_text

root = snapshot_download('Dhanushkumaramk/minigpt-techqa', allow_patterns='technical-v3/*')
folder = root + '/technical-v3'
model = GPTModel(GPTConfig.from_yaml(folder + '/model.yaml'))
model.load_state_dict(load_file(folder + '/model.safetensors'))
model.eval()
tokenizer = BytePairTokenizer.load(folder + '/tokenizer.json')
print(generate_text(model, tokenizer, 'Explain JSON parsing.', max_new_tokens=32))
```

Pin a Hub commit revision for exact reproduction. The example can return an
incorrect response; normal use needs the training prompt format and reference.
The source API's current loader expects the project's local `.pt` format, while
the Hub file uses safetensors as shown above.

## Terms and attribution

The lineage includes TinyStories (source register: CDLA Sharing 1.0) and NVIDIA
TechQA-RAG-Eval (dataset card: Apache-2.0; original IBM support content). Python
documentation terms are at https://docs.python.org/3.11/license.html and PostgreSQL
terms at https://www.postgresql.org/about/licence/. Source notices are retained
locally; the source register records the transformations and data inventory.
This card does not assert a new blanket weight license or endorsement by those
projects. See DATA_SOURCES.md and the tracked technical-v3 report for detail.
