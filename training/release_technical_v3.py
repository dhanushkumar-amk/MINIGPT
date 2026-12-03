"""Export the v3 research checkpoint and publish a versioned folder on Hugging Face."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import torch
from safetensors.torch import save_file,load_file

from model import GPTConfig,GPTModel


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default='experiments/hf_release_v3')
    parser.add_argument('--upload',action='store_true')
    parser.add_argument('--repo-id',default=None)
    args=parser.parse_args();torch.set_num_threads(4)
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    checkpoint=Path('experiments/technical_v3_full/best_checkpoint.pt')
    config=GPTConfig.from_yaml('configs/medium.yaml')
    model=GPTModel(config).eval()
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.load_state_dict(payload['model_state_dict'])
    save_file({k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()},str(out/'model.safetensors'))
    restored=GPTModel(config).eval();restored.load_state_dict(load_file(str(out/'model.safetensors')))
    with torch.inference_mode():
        ids=torch.tensor([[1,2,3,4]])
        torch.testing.assert_close(model(ids),restored(ids),atol=0,rtol=0)
    (out/'config.json').write_text(json.dumps(config.to_dict(),indent=2)+'\n',encoding='utf8')
    shutil.copyfile('configs/medium.yaml',out/'model.yaml')
    shutil.copyfile('tokenizer/tokenizer.json',out/'tokenizer.json')
    shutil.copyfile('docs/technical_v3_model_card.md',out/'README.md')
    shutil.copyfile('DATA_SOURCES.md',out/'DATA_SOURCES.md')
    benchmark=json.loads(Path('evaluation/results/technical_v3/benchmark.json').read_text(encoding='utf8'))
    aggregate={name:{k:v for k,v in row['test'].items() if k!='results'} for name,row in benchmark['models'].items()}
    (out/'evaluation.json').write_text(json.dumps(aggregate,indent=2)+'\n',encoding='utf8')
    manifest=dict(format='custom-minigpt-safetensors',training_run=json.loads(Path('experiments/technical_v3_full/run.json').read_text(encoding='utf8'))['experiment_id'],
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_checkpoint_sha256=sha(checkpoint),weights_sha256=sha(out/'model.safetensors'),
        tokenizer_sha256=sha(out/'tokenizer.json'),safetensors_roundtrip_exact=True,
        best_epoch=payload['epoch'],fresh_test_examples=20,warning='Research checkpoint. Zero exact matches on 16 answerable fresh test questions. Retrieval demo is a separate catalog lookup system.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    if args.upload:
        from huggingface_hub import HfApi,hf_hub_download
        api=HfApi();account=api.whoami();repo=args.repo_id or account['name']+'/minigpt-techqa'
        api.create_repo(repo_id=repo,repo_type='model',exist_ok=True,private=False)
        commit=api.upload_folder(repo_id=repo,folder_path=str(out),path_in_repo='technical-v3',
            allow_patterns=['README.md','DATA_SOURCES.md','model.safetensors','model.yaml','config.json','tokenizer.json','evaluation.json','manifest.json'],
            commit_message='Publish technical v3 research checkpoint with held-out limitations')
        info=api.model_info(repo,files_metadata=True)
        files={file.rfilename:file for file in info.siblings}
        expected='technical-v3/model.safetensors'
        if expected not in files:raise RuntimeError('Uploaded weights missing from Hub file listing')
        downloaded=hf_hub_download(repo_id=repo,filename=expected,revision=commit.oid)
        if sha(downloaded)!=manifest['weights_sha256']:
            raise RuntimeError('Remote checkpoint hash does not match the prepared release')
        receipt=dict(repo_id=repo,commit_url=commit.commit_url,commit_sha=commit.oid,
            model_url=f'https://huggingface.co/{repo}/tree/main/technical-v3',
            remote_weights_bytes=files[expected].size,uploaded=True,
            remote_weights_sha256_verified=True,
            note='Versioned folder preserves existing root model files. Weights and tokenizer use custom MiniGPT loaders.')
        receipt_path=Path('evaluation/results/technical_v3/huggingface_upload.json')
        receipt_path.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
        print(json.dumps(receipt,indent=2))
    else:print(f'Prepared validated v3 release at {out}')


if __name__=='__main__':main()
