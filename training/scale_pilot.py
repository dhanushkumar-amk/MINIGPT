"""Isolated memory, memorization and bounded pretraining checks for a new model."""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from data.prepare_wikitext_pilot import ExactNextTokenDataset, sha
from data.sft_dataset import collate_sft_batch
from inference.generation import generate_tokens
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.checkpoint import save_checkpoint
from training.optimization import create_adamw, create_warmup_cosine_scheduler
from training.trainer import Trainer


def write_prefix(source, destination, targets, *, vocab_size):
    """Copy exactly targets+1 IDs, preserving the final next-token position."""
    source, destination = Path(source), Path(destination)
    ids = np.memmap(source, mode='r', dtype='<u2')
    if targets < 1 or targets >= len(ids):
        raise ValueError('Target budget must fit the existing source stream')
    prefix = ids[:targets+1]
    if int(prefix.max()) >= vocab_size:
        raise ValueError('Source IDs exceed the configured vocabulary')
    if destination.exists():
        raise ValueError('Preserve existing selected data')
    destination.parent.mkdir(parents=True, exist_ok=True)
    prefix.tofile(destination)
    return dict(source=str(source), source_sha256=sha(source), target_tokens=targets,
                stored_ids=targets+1, sha256=sha(destination))


def initial_weight_hash(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(str(tuple(parameter.shape)).encode())
        digest.update(parameter.detach().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def batch_accuracy(trainer, batch):
    inputs, targets = (x.to(trainer.device) for x in batch)
    trainer.model.eval()
    with trainer._autocast():
        predicted = trainer.model(inputs).argmax(-1)
    mask = targets.ne(-100)
    return float((predicted.eq(targets) & mask).sum()/mask.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['memory','overfit','pretrain'], required=True)
    parser.add_argument('--model-config', default='configs/125m.yaml')
    parser.add_argument('--training-config', default='configs/125m_pilot.yaml')
    parser.add_argument('--dataset', default='data/processed/wikitext_31m')
    parser.add_argument('--output-dir', default='experiments/minigpt_125m')
    parser.add_argument('--results-dir', default='evaluation/results/minigpt_125m')
    args = parser.parse_args()
    root, results = Path(args.output_dir), Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    if (results/f'{args.stage}.json').exists() or (results/f'{args.stage}_failure.json').exists():
        raise ValueError('Preserve completed/failed stages; choose a fresh experiment namespace')
    config = GPTConfig.from_yaml(args.model_config)
    settings = yaml.safe_load(Path(args.training_config).read_text(encoding='utf-8-sig'))
    train, pilot = settings['training'], settings['pilot']
    if train['micro_batch_size'] != 1:
        raise ValueError('This staged memory gate is specified for microbatch one')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('The configured pilot requires a BF16-capable CUDA device')
    torch.set_num_threads(train['cpu_threads'])
    torch.cuda.set_per_process_memory_fraction(train['gpu_memory_fraction'])
    tokenizer = BytePairTokenizer.load('tokenizer/tokenizer.json')
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError('Tokenizer vocabulary differs from model configuration')
    source = Path(args.dataset)
    manifest = json.loads((source/'manifest.json').read_text())
    if sha('tokenizer/tokenizer.json') != manifest['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from source stream provenance')
    root.mkdir(parents=True, exist_ok=True)
    protocol = dict(model_config=config.to_dict(), settings=settings,
        dataset=str(source), dataset_manifest_sha256=sha(source/'manifest.json'),
        tokenizer_sha256=manifest['tokenizer_sha256'], initialization='fresh random weights per stage; no 13.9M checkpoint loaded',
        selection='Memory gate: finite real updates; memorization gate: loss<=0.2 and token accuracy>=0.95 on one training window; pilot: fixed budget and before/after validation/test, no test tuning.',
        scope='Training-pipeline pilot, not a QA-trained or serving-ready model. Reuses existing training-only corpus prefixes; no new data download. The old model training count is not inherited.')
    protocol_path = results/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('Experiment protocol changed; use a fresh namespace')
    protocol_path.write_text(json.dumps(protocol, indent=2)+'\n', encoding='utf8')
    selection_path = results/'data_selection.json'
    if not selection_path.exists():
        selection = {}
        for split, quota in [('train',pilot['training_targets']),('validation',pilot['validation_targets']),('test',pilot['test_targets'])]:
            path = source/f'{split}.bin'
            if sha(path) != manifest['splits'][split]['sha256']:
                raise ValueError('Source stream differs from its manifest')
            selection[split] = write_prefix(path,root/'tokens'/f'{split}.bin',quota,vocab_size=config.vocab_size)
        selection_path.write_text(json.dumps(selection,indent=2)+'\n',encoding='utf8')
    selection = json.loads(selection_path.read_text())
    for split, row in selection.items():
        if sha(root/'tokens'/f'{split}.bin') != row['sha256']:
            raise ValueError('Selected token stream changed')
    if args.stage != 'memory':
        required = ['memory']+(['overfit'] if args.stage=='pretrain' else [])
        for stage in required:
            if not json.loads((results/f'{stage}.json').read_text())['passed']:
                raise ValueError(f'{stage} gate did not pass')
    random.seed(train['seed']); np.random.seed(train['seed']); torch.manual_seed(train['seed']); torch.cuda.manual_seed_all(train['seed'])
    model = GPTModel(config)
    if model.count_parameters() != config.parameter_count:
        raise ValueError('Module and estimated parameter counts differ')
    fingerprint = initial_weight_hash(model)
    collate = partial(collate_sft_batch,pad_id=tokenizer.special_to_id['<pad>'])
    data = {s:ExactNextTokenDataset(root/'tokens'/f'{s}.bin',context_length=config.context_length) for s in selection}
    loaders = {s:DataLoader(d,batch_size=1,shuffle=False,collate_fn=collate,
                  generator=torch.Generator().manual_seed(train['seed'])) for s,d in data.items()}
    one = collate([data['train'][0]])
    learning_rate = pilot['overfit_learning_rate'] if args.stage=='overfit' else train['learning_rate']
    optimizer = create_adamw(model,learning_rate=learning_rate,weight_decay=0. if args.stage=='overfit' else train['weight_decay'])
    # Avoid the extra tensor-list workspace of CUDA foreach AdamW on this 8GB device.
    optimizer.defaults['foreach'] = train['adamw_foreach']
    for group in optimizer.param_groups: group['foreach'] = train['adamw_foreach']
    accumulation = train['gradient_accumulation_steps'] if args.stage=='pretrain' else 1
    updates = math.ceil(len(loaders['train'])/accumulation)
    scheduler = create_warmup_cosine_scheduler(optimizer,warmup_steps=train['warmup_steps'],total_steps=updates,
        min_learning_rate=train['min_learning_rate']) if args.stage=='pretrain' else None
    trainer = Trainer(model,optimizer,device='cuda',precision=train['precision'],scheduler=scheduler,
        max_grad_norm=train['max_grad_norm'],gradient_accumulation_steps=accumulation,
        thermal_config={**train['thermal'],'log_path':str(root/f'{args.stage}_thermal.jsonl')})
    result = dict(stage=args.stage,parameters=model.count_parameters(),initial_weights_digest=fingerprint,
        hardware=dict(gpu=torch.cuda.get_device_name(0),gpu_total_mib=torch.cuda.get_device_properties(0).total_memory/1024**2,
                      pytorch=torch.__version__,cuda=torch.version.cuda,cpu_threads=torch.get_num_threads()),passed=False)
    try:
        if args.stage=='memory':
            before = trainer.evaluate([one])
            loss = trainer.train_epoch([one]*pilot['memory_updates'])
            after = trainer.evaluate([one])
            result.update(before_loss=before,after_loss=after,training_loss=loss,training=trainer._last_train_stats,
                          optimizer_updates=trainer.global_step,peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2)
            result['passed'] = math.isfinite(after) and trainer.global_step==pilot['memory_updates']
        elif args.stage=='overfit':
            before = trainer.evaluate([one]); history=[]; peak=0.; total_seconds=0.
            while trainer.global_step < pilot['overfit_max_updates']:
                steps = min(pilot['overfit_check_interval'],pilot['overfit_max_updates']-trainer.global_step)
                loss = trainer.train_epoch([one]*steps)
                peak=max(peak,trainer._last_train_stats['peak_gpu_memory_mb']); total_seconds+=trainer._last_train_stats['duration_seconds']
                evaluated=trainer.evaluate([one]); accuracy=batch_accuracy(trainer,one)
                history.append(dict(update=trainer.global_step,train_loss=loss,evaluation_loss=evaluated,token_accuracy=accuracy))
                print(f'Overfit {trainer.global_step}: loss={evaluated:.4f}, token accuracy={accuracy:.1%}',flush=True)
                result['passed']=evaluated<=pilot['overfit_max_loss'] and accuracy>=pilot['overfit_min_token_accuracy']
                if result['passed']:break
            prefix_ids=one[0][0,:16].tolist()
            prefix=tokenizer.decode(prefix_ids,skip_special_tokens=False)
            trainer.thermal_guard.check()
            with trainer._autocast():
                generated=generate_tokens(model,one[0][:,:16].to(trainer.device),max_new_tokens=48,
                    eos_token_id=None,temperature=0.,top_p=1.,repetition_penalty=1.)
            completion=tokenizer.decode(generated[0,16:].tolist(),skip_special_tokens=True)
            result.update(before_loss=before,history=history,optimizer_updates=trainer.global_step,
                training_seconds=total_seconds,peak_gpu_tensor_mib=peak,
                supervised_target_presentations=trainer.global_step*int(one[1].ne(-100).sum()),
                memorized_example=dict(prefix=prefix,generated=completion,reference=tokenizer.decode(one[0][0,16:64].tolist(),skip_special_tokens=True)),
                scope='Deliberate memorization of one 256-target training window; not validation, factual QA or generalization.')
        else:
            before={s:dict(loss=(loss:=trainer.evaluate(loaders[s])),perplexity=math.exp(loss)) for s in ['validation','test']}
            def progress(update,micro):
                if update%16==0:
                    print(f'Pilot: {micro*config.context_length:,}/{pilot["training_targets"]:,} targets; update {update}/{updates}',flush=True)
                if update%train['checkpoint_interval']==0:
                    save_checkpoint(root/'progress_checkpoint.pt',model=model,optimizer=optimizer,scheduler=scheduler,scaler=trainer.scaler,
                        epoch=1,global_step=update,micro_batches=micro,in_epoch=True,model_config=config.to_dict(),
                        extra=dict(stage='125m_pretraining_pilot',targets_completed=micro*config.context_length))
            loss=trainer.train_epoch(loaders['train'],checkpoint_callback=progress)
            stats=dict(trainer._last_train_stats)
            if stats['tokens']!=pilot['training_targets']:raise RuntimeError('Exact training budget mismatch')
            after={s:dict(loss=(value:=trainer.evaluate(loaders[s])),perplexity=math.exp(value)) for s in ['validation','test']}
            checkpoint=root/'pilot_checkpoint.pt'
            save_checkpoint(checkpoint,model=model,optimizer=optimizer,scheduler=scheduler,scaler=trainer.scaler,
                epoch=1,global_step=trainer.global_step,micro_batches=0,in_epoch=False,model_config=config.to_dict(),
                extra=dict(stage='125m_pretraining_pilot',qa_finetuned=False,training_target_tokens=stats['tokens'],
                           cumulative_wikipedia_training_targets=stats['tokens'],tokenizer_sha256=protocol['tokenizer_sha256']))
            result.update(before=before,after=after,training_loss=loss,training=stats,optimizer_updates=trainer.global_step,
                          checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),qa_finetuned=False,
                          cumulative_wikipedia_training_targets=stats['tokens'])
            result['passed']=after['validation']['loss']<before['validation']['loss'] and math.isfinite(after['test']['loss'])
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            raise FloatingPointError('Non-finite model weights')
        (results/f'{args.stage}.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
        print(json.dumps(result,indent=2),flush=True)
        if not result['passed']:raise RuntimeError('Stage failed its predeclared gate')
    except Exception as error:
        failure=dict(stage=args.stage,error_type=type(error).__name__,error=str(error),partial_result=result)
        (results/f'{args.stage}_failure.json').write_text(json.dumps(failure,indent=2)+'\n',encoding='utf8')
        raise


if __name__=='__main__':main()
