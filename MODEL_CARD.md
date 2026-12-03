---
language:
  - en
tags:
  - pytorch
  - minigpt
  - educational
  - technical-qa
datasets:
  - roneneldan/TinyStories
  - nvidia/TechQA-RAG-Eval
model-index:
  - name: MiniGPT medium TechQA full SFT
    results: []
---

# MiniGPT medium TechQA research checkpoints

Educational decoder-only Transformer implemented in custom PyTorch code:
[source repository](https://github.com/dhanushkumar-amk/MINIGPT).
These are experimental checkpoints for studying adaptation and inference systems.
They are not reliable technical-support assistants.

A later technical-v2 training cycle is documented in the [training report](https://github.com/dhanushkumar-amk/MINIGPT/blob/main/evaluation/results/technical_v2/report.md). Its local checkpoints are separate from the prepared release described below and also remain unreliable on generated technical answers.

A [technical-v3 research release](https://huggingface.co/Dhanushkumaramk/minigpt-techqa/tree/main/technical-v3) is now published in a versioned folder. Its separate model card and fresh-test report document zero answerable exact matches. The artifact descriptions below refer to the earlier full-SFT/merged-LoRA package.

## Artifacts and architecture

The prepared release's root `model.safetensors` contains full-SFT inference weights.
`lora_merged/model.safetensors` contains the separately trained rank-eight LoRA
update merged into its technical-continuation base. Each model is self-contained;
no optimizer, RNG state or dataset text is included. `config.json`, `model.yaml`,
the custom BPE `tokenizer.json`, and `manifest.json` describe the release and hashes.

Both use the medium baseline: 13,891,584 parameters, 6 layers, hidden width 384,
6 attention heads, 256-token context, 8,192-token vocabulary, learned positions,
LayerNorm, GELU and tied token/output embeddings. The merged LoRA model has the
same parameter shapes as the full-SFT model. Modern architecture experiments in
the repository are separate and do not describe these weights.

## Training

TinyStories pretraining was followed by technical-document continuation with
TinyStories replay, then three epochs on 481 prepared TechQA training records.
Validation/test were 60/61 records. Both full SFT and LoRA used seed 42, batch two,
BF16 CUDA, peak LR 1e-5, minimum LR 1e-6, warmup ten and answer-only loss masking.
LoRA rank eight, alpha sixteen adapters targeted attention QKV/output projections
and trained 110,592 parameters. Long prompt/documentation/answer truncation was
necessary for the short context. The tokenizer remained story-trained.

See [training methodology](https://github.com/dhanushkumar-amk/MINIGPT/blob/main/docs/training_methodology.md)
and the release manifest's run IDs for provenance.

## Evaluation and limitations

Full SFT final validation loss was 4.2619; LoRA was 5.3479. With validation-selected
sampling, held-out reference-word overlap precision was .2055 for full SFT and
.0659 for LoRA over 61 test examples. Exact-match rate was zero for both. Overlap
is a lexical proxy, not semantic accuracy; many generations are fragmented,
irrelevant, repetitive or story-like. Selected decoding was temperature .5, top-k
20, top-p .85 and repetition penalty 1.2, with 48 new tokens maximum.

The separate Phase 17 greedy, 32-token evaluation of full SFT reported test
conditional answer loss 4.4306, perplexity 83.98 and zero exact matches. These
settings differ from the sampling comparison above. Technical-document perplexity
improved after continuation but did not establish useful QA behavior.

The model can hallucinate commands, facts or instructions and has not been validated
for production decisions. It has no tool-use, reasoning, safety or general-assistant
performance guarantee. Do not execute generated technical commands without review.
Its small capacity, narrow data, short context and English-heavy training constrain
generalization. Quantization measurements refer to separately converted versions,
not these FP32 safetensors files.

## Loading

This is custom MiniGPT, not a Transformers AutoModel checkpoint. Clone the source,
install its requirements plus `requirements-release.txt`, then load local release
files from the repository root:

```python
import torch
from safetensors.torch import load_file
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer
from inference.generation import generate_text

folder = "experiments/hf_release"  # or a downloaded snapshot directory
config = GPTConfig.from_yaml(f"{folder}/model.yaml")
model = GPTModel(config)
model.load_state_dict(load_file(f"{folder}/model.safetensors"))
model.eval()
tokenizer = BytePairTokenizer.load(f"{folder}/tokenizer.json")
print(generate_text(model, tokenizer, "Explain a database connection error.",
                    max_new_tokens=32, temperature=0.0))
```

To load merged LoRA, use its subdirectory's config/weights and the root tokenizer.
The FastAPI loader currently expects the project's full `.pt` inference checkpoint
format; safetensors can be loaded as above or wrapped locally into that format.
Only load pickle checkpoints from sources you trust.

## Data attribution and distribution

TinyStories is listed as CDLA Sharing 1.0 in the project source register. NVIDIA
TechQA-RAG-Eval declares Apache-2.0, with original IBM technical-support content.
Dataset declarations are not a claim that every artifact has the same license.
No new blanket model-weight license is asserted here. Retain source attribution
and consult the recorded source terms when redistributing weights or source text.
See [DATA_SOURCES.md](https://github.com/dhanushkumar-amk/MINIGPT/blob/main/DATA_SOURCES.md).

## Release status

This card is tracked before Hub publication. Local preparation does not imply an
upload succeeded. `manifest.json` identifies prepared weight hashes; a successful
publishing command writes a separate upload receipt with Hub commit details.
