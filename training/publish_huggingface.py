"""Prepare inference-only safetensors, verify logits, and optionally upload to Hub."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.lora import apply_lora, load_lora_adapter


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.inference_mode()
def prepare(output):
    if (output/'manifest.json').exists():
        raise ValueError('release directory already prepared; choose a new --output-dir')
    output.mkdir(parents=True, exist_ok=True)
    config = GPTConfig.from_yaml('configs/medium.yaml')
    tokenizer = BytePairTokenizer.load('tokenizer/tokenizer.json')
    prompt = torch.tensor([tokenizer.encode('Technical release verification.')])
    results = []
    for variant in ('full', 'lora'):
        run = json.loads(Path(f'experiments/quality_{variant}/run.json').read_text(encoding='utf8'))
        source = run['checkpoint'] if variant=='full' else run['pretrained_checkpoint']
        model = GPTModel(config).eval()
        model.load_state_dict(torch.load(source, map_location='cpu', weights_only=False)['model_state_dict'])
        if variant=='lora':
            adapter = torch.load(run['checkpoint'], map_location='cpu', weights_only=False)
            apply_lora(model, rank=adapter['rank'], alpha=adapter['alpha'])
            load_lora_adapter(model, run['checkpoint'])
            expected = model(prompt)
            base = GPTModel(config).eval()
            base.load_state_dict(torch.load(source, map_location='cpu', weights_only=False)['model_state_dict'])
            for name, weights in adapter['adapters'].items():
                layer = base.get_submodule(name)
                layer.weight.add_(weights['lora_B'] @ weights['lora_A'], alpha=adapter['alpha']/adapter['rank'])
            torch.testing.assert_close(base(prompt), expected, atol=2e-5, rtol=2e-4)
            model = base
        expected = model(prompt)
        folder = output if variant=='full' else output/'lora_merged'
        folder.mkdir(parents=True, exist_ok=True)
        # Clone tensors to avoid shared-storage serialization ambiguity.
        save_file({name: tensor.detach().cpu().contiguous().clone() for name,tensor in model.state_dict().items()}, str(folder/'model.safetensors'))
        (folder/'config.json').write_text(json.dumps(config.to_dict(),indent=2)+'\n',encoding='utf8')
        shutil.copyfile('configs/medium.yaml',folder/'model.yaml')
        restored = GPTModel(config).eval()
        restored.load_state_dict(load_file(str(folder/'model.safetensors')))
        torch.testing.assert_close(restored(prompt), expected, atol=0, rtol=0)
        results.append(dict(variant=variant, run_id=run['experiment_id'], source_sha256=sha256(source),
            adapter_sha256=sha256(run['checkpoint']) if variant=='lora' else None,
            training_config=run['training_config'], model_config=config.to_dict(),
            weight_path=str((folder/'model.safetensors').relative_to(output)).replace('\\','/'),
            weight_sha256=sha256(folder/'model.safetensors'),
            safetensors_roundtrip_exact=True, lora_merge_verified=variant=='lora'))
    shutil.copyfile('tokenizer/tokenizer.json', output/'tokenizer.json')
    shutil.copyfile('MODEL_CARD.md', output/'README.md')
    shutil.copyfile('DATA_SOURCES.md', output/'DATA_SOURCES.md')
    manifest = dict(format='custom-minigpt-safetensors', variants=results,
        tokenizer_sha256=sha256(output/'tokenizer.json'), published=False,
        note='Inference weights only; load with repository GPTModel and BytePairTokenizer, not Transformers AutoModel.')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='experiments/hf_release')
    parser.add_argument('--upload', action='store_true')
    parser.add_argument('--repo-id', help='Hub namespace/model repository')
    parser.add_argument('--public', action='store_true', help='Create a public repository; new repositories are private by default')
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = Path(args.output_dir)
    if not (output/'manifest.json').exists():
        prepare(output)
    if args.upload:
        from huggingface_hub import HfApi, get_token
        if not get_token():
            parser.error('upload needs local hf auth login; never put a token in the command or chat')
        api = HfApi()
        account = api.whoami()  # Validate authentication before creating a repository.
        args.repo_id = args.repo_id or f"{account['name']}/minigpt-techqa"
        api.create_repo(args.repo_id, repo_type='model', private=not args.public, exist_ok=True)
        # Exclude any unexpected files and local receipts from the upload.
        files = ['README.md', 'DATA_SOURCES.md', 'manifest.json', 'tokenizer.json',
                 'model.safetensors', 'model.yaml', 'config.json',
                 'lora_merged/model.safetensors', 'lora_merged/model.yaml', 'lora_merged/config.json']
        manifest = json.loads((output/'manifest.json').read_text(encoding='utf8'))
        for variant in manifest['variants']:
            if sha256(output/variant['weight_path']) != variant['weight_sha256']:
                raise ValueError('prepared weights changed; create a fresh release directory')
        commit = api.upload_folder(repo_id=args.repo_id, folder_path=str(output), allow_patterns=files,
                                   commit_message='Publish verified MiniGPT full-SFT and merged-LoRA research weights')
        receipt = dict(repo_id=args.repo_id, commit_url=commit.commit_url, commit_sha=commit.oid, uploaded=True)
        (output/'upload_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
        print(json.dumps(receipt,indent=2))
    else:
        print(f'Prepared release at {output}; no Hub upload requested.')


if __name__ == '__main__':
    main()
