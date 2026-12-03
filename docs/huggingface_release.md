# Hugging Face release

## Prepared artifacts

`experiments/hf_release/` contains full-SFT and merged-LoRA FP32 safetensors,
model configuration, custom tokenizer, model card and manifest. Source `.pt`
optimizer/RNG checkpoints and datasets are excluded. The LoRA merge is checked
against the live adapted model and both safetensors reloads reproduce logits exactly.
The [tracked manifest](release_manifest.json) records source and output hashes.
The model card explains this project's custom loading path and known limitations.

No authenticated Hub session was available when this package was prepared. There
was also no Hugging Face plugin connection. Preparation is complete; upload is pending.

## Upload

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-release.txt
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\python.exe -m training.publish_huggingface --upload --public
```

Login locally; do not paste access tokens into chat, source files or command
arguments. The default destination is the authenticated account's
`username/minigpt-techqa`. Set `--repo-id username/another-name` to choose another
repository. `--public` creates a public repository; omit it to create a private
one. Existing repository visibility is preserved by `exist_ok=True`.

The script validates authentication, verifies prepared weight hashes, creates
the repository if needed, and uploads an explicit allowlist. A successful upload
writes `experiments/hf_release/upload_receipt.json` with the Hub commit URL/SHA.
Use that receipt to update the checklist's publication item. The preparation
manifest retains `published: false` as a preparation-time record; the upload
receipt is the publication evidence.

To rebuild from local trusted training artifacts, choose a fresh output path:

```powershell
.\.venv\Scripts\python.exe -m training.publish_huggingface --output-dir experiments/hf_release_v2
```

This release does not assert a new blanket weight license. Its model card and
source register retain training data attribution and distribution notes. It is
not a Hugging Face Transformers AutoModel or hosted Inference API package.
