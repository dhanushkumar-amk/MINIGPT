# Hugging Face release

## Published technical v3

The [v3 research checkpoint](https://huggingface.co/Dhanushkumaramk/minigpt-techqa/tree/main/technical-v3) is now public. Its [receipt](../evaluation/results/technical_v3/huggingface_upload.json) records the Hub commit and verified remote weight hash. It is stored in a versioned folder, preserving the existing root files. The fresh test still had zero exact matches on answerable questions; this is a research artifact, not a reliable technical assistant.

To republish that release, run `python -m training.release_technical_v3 --upload`. The older full-SFT/merged-LoRA preparation workflow is described below.

## Prepared artifacts

`experiments/hf_release/` contains full-SFT and merged-LoRA FP32 safetensors,
model configuration, custom tokenizer, model card and manifest. Source `.pt`
optimizer/RNG checkpoints and datasets are excluded. The LoRA merge is checked
against the live adapted model and both safetensors reloads reproduce logits exactly.
The [tracked manifest](release_manifest.json) records source and output hashes.
The model card explains this project's custom loading path and known limitations.

The older package was prepared before Hub login. The technical-v3 publication above is now complete; its receipt does not claim the old merged-LoRA package was uploaded by this session.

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
