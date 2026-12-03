"""Run an exact-budget Wikipedia continuation with before/after evaluation."""
from __future__ import annotations

import argparse
from functools import partial
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from data.prepare_wikitext_pilot import ExactNextTokenDataset, sha
from data.sft_dataset import collate_sft_batch
from evaluation.evaluate_general_technical import evaluate
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.checkpoint import save_checkpoint
from training.optimization import create_adamw, create_warmup_cosine_scheduler
from training.trainer import Trainer


def trained_probes():
    source=Path('data/processed/general_technical_v1/train.jsonl')
    if not source.exists():
        raise FileNotFoundError('Prepare direct-answer data first: python -m data.prepare_general_technical')
    rows=[json.loads(line) for line in source.read_text(encoding='utf8').splitlines()]
    from data.prepare_general_technical import prompt
    questions=['hi','hello','What is Python?','What is SQL?','What is an API?',
        'What is Git?','What is Docker?','What is RAM?','What is machine learning?',
        'What is a database?','What is HTTP?','What is JSON?',
        'How do I parse a JSON string in Python?']
    return [{**next(r for r in rows if r['prompt']==prompt(q)),
             'evaluation_kind':'trained_prompt_regression_check'} for q in questions]


def serving_eligible(before,after,expected_probes):
    results=after['trained_qa_checks']['results']
    return (after['validation']['loss']<before['validation']['loss']
            and expected_probes>0 and len(results)==expected_probes
            and all(row['exact_match'] for row in results))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='data/processed/wikitext_1m')
    parser.add_argument('--initialize-from',default='experiments/general_technical_refined/best_checkpoint.pt')
    parser.add_argument('--training-config',default='configs/wikitext_1m.yaml')
    parser.add_argument('--output-dir',default='experiments/wikitext_1m')
    parser.add_argument('--target-tokens',type=int,default=1_000_000)
    parser.add_argument('--checkpoint-name',default=None,help='Optional filename for the new checkpoint')
    args=parser.parse_args()
    if args.checkpoint_name and Path(args.checkpoint_name).name!=args.checkpoint_name:
        parser.error('--checkpoint-name must be a filename inside the output directory')
    out=Path(args.output_dir)
    if out.exists() and any(out.iterdir()):parser.error('Use a fresh output directory')
    settings=yaml.safe_load(Path(args.training_config).read_text(encoding='utf-8-sig'))['training']
    seed=int(settings['seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(int(settings['cpu_threads']))
    if not torch.cuda.is_available():raise RuntimeError('This pilot config requires CUDA')
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_per_process_memory_fraction(float(settings['gpu_memory_fraction']))
    root=Path(args.dataset);manifest=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    tokenizer=BytePairTokenizer.load('tokenizer/tokenizer.json')
    if sha('tokenizer/tokenizer.json')!=manifest['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from the prepared corpus')
    config=GPTConfig.from_yaml('configs/medium.yaml')
    loaders={}
    for split in ['train','validation','test']:
        path=root/f'{split}.bin'
        if sha(path)!=manifest['splits'][split]['sha256']:raise ValueError(f'{split} stream hash mismatch')
        data=ExactNextTokenDataset(path,context_length=config.context_length)
        assert len(data.tokens)-1==manifest['splits'][split]['target_tokens']
        loaders[split]=DataLoader(data,batch_size=settings['micro_batch_size'],shuffle=False,
            collate_fn=partial(collate_sft_batch,pad_id=tokenizer.special_to_id['<pad>']))
    quota=manifest['splits']['train']['target_tokens']
    if args.target_tokens<1 or quota!=args.target_tokens:
        raise ValueError('Prepared training targets differ from the explicitly requested budget')
    payload=torch.load(args.initialize_from,map_location='cpu',weights_only=False)
    if not config.matches_saved_dict(payload['model_config']):raise ValueError('Source model config mismatch')
    source_extra=payload.get('extra',{})
    prior_targets=source_extra.get('cumulative_wikipedia_training_targets',source_extra.get('training_target_tokens',0))
    model=GPTModel(config);model.load_state_dict(payload['model_state_dict']);del payload
    optimizer=create_adamw(model,learning_rate=settings['learning_rate'],weight_decay=settings['weight_decay'])
    total_updates=math.ceil(len(loaders['train'])/settings['gradient_accumulation_steps'])
    scheduler=create_warmup_cosine_scheduler(optimizer,warmup_steps=settings['warmup_steps'],
        total_steps=total_updates,min_learning_rate=settings['min_learning_rate'])
    out.mkdir(parents=True,exist_ok=True)
    trainer=Trainer(model,optimizer,device='cuda',precision=settings['precision'],scheduler=scheduler,
        gradient_accumulation_steps=settings['gradient_accumulation_steps'],max_grad_norm=settings['max_grad_norm'],
        thermal_config={**settings['thermal'],'log_path':str(out/'baseline_thermal.jsonl')})
    protocol=dict(training_targets=quota,seed=seed,source_checkpoint=args.initialize_from,
        previous_wikipedia_training_targets=prior_targets,cumulative_wikipedia_training_targets=prior_targets+quota,
        source_checkpoint_sha256=sha(args.initialize_from),dataset_manifest_sha256=sha(root/'manifest.json'),
        tokenizer_sha256=manifest['tokenizer_sha256'],source_revision=manifest['revision'],
        decoding='Fixed greedy, up to 96 new tokens, no retrieval.',
        deployment_rule='Require improved Wikipedia validation and all 13 trained QA probes exact; a zero-correct source checkpoint cannot qualify vacuously. No automatic serving replacement.',
        warning='One short continuation experiment; not evidence of reliable Wikipedia factual question answering. Test used only for a fixed before/after comparison, never tuning.')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')
    probes=trained_probes()

    def assess():
        model.eval()
        result={split:dict(loss=(loss:=trainer.evaluate(loaders[split])),perplexity=math.exp(loss),
                           target_tokens=manifest['splits'][split]['target_tokens']) for split in ['validation','test']}
        result['trained_qa_checks']=evaluate(model,tokenizer,probes,trainer.thermal_guard)
        return result

    print('Evaluating source checkpoint before training',flush=True)
    before=assess()
    (out/'before.json').write_text(json.dumps(before,indent=2)+'\n',encoding='utf8')
    trainer.thermal_guard.path=out/'thermal.jsonl'
    started=time.perf_counter()

    def progress(epoch,update,micro):
        targets=min(micro*settings['micro_batch_size']*config.context_length,quota)
        if update%25==0 or micro==len(loaders['train']):
            elapsed=time.perf_counter()-started
            print(f'Trained {targets:,}/{quota:,} target tokens; update {update}/{total_updates}; {targets/elapsed:,.0f} tokens/s; ETA {(quota-targets)/(targets/elapsed):.0f}s',flush=True)
        if update%settings['checkpoint_interval']==0:
            save_checkpoint(out/'progress_checkpoint.pt',model=model,optimizer=optimizer,scheduler=scheduler,
                scaler=trainer.scaler,epoch=epoch,global_step=update,micro_batches=micro,in_epoch=True,
                model_config=config.to_dict(),extra={'training_target_budget':quota,'targets_completed':targets})

    # Use train_epoch directly so before/after validation is counted separately from training time.
    loss=trainer.train_epoch(loaders['train'],checkpoint_callback=lambda update,micro:progress(1,update,micro))
    stats=dict(trainer._last_train_stats)
    if stats['tokens']!=quota:raise RuntimeError(f'Token quota mismatch: {stats["tokens"]}')
    label=f'{quota//1_000_000}m' if quota%1_000_000==0 else str(quota)
    checkpoint=out/(args.checkpoint_name or f'minigpt-medium_wikipedia_{label}.pt')
    save_checkpoint(checkpoint,model=model,optimizer=optimizer,scheduler=scheduler,scaler=trainer.scaler,
        epoch=1,global_step=trainer.global_step,micro_batches=0,in_epoch=False,model_config=config.to_dict(),
        extra={'training_target_tokens':quota,'cumulative_wikipedia_training_targets':prior_targets+quota,
               'source_checkpoint':args.initialize_from})
    trainer.thermal_guard.path=out/'evaluation_thermal.jsonl'
    print(f'Evaluating completed {quota:,}-token checkpoint',flush=True)
    after=assess()
    approved=serving_eligible(before,after,len(probes))
    result=dict(protocol=protocol,model_config=config.to_dict(),training_config=settings,
        hardware=dict(gpu=torch.cuda.get_device_name(0),pytorch=torch.__version__,cuda=torch.version.cuda,cpu_threads=torch.get_num_threads()),
        before=before,after=after,training=dict(loss=loss,optimizer_updates=trainer.global_step,**stats),
        checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
        source_checkpoint_unchanged=sha(args.initialize_from)==protocol['source_checkpoint_sha256'],
        eligible_for_serving_by_frozen_rule=approved,
        serving_checkpoint_automatically_changed=False)
    (out/'run.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['before','after','protocol','model_config','training_config']},indent=2),flush=True)


if __name__=='__main__':main()
