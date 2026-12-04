"""Validation-selected QA recovery with Wikipedia replay and preserved branches."""
import argparse
import json
import math
from pathlib import Path
import random
from functools import partial
from collections import Counter

import torch
from torch.utils.data import DataLoader

from data.prepare_wikitext_pilot import ExactNextTokenDataset, sha
from data.sft_dataset import InstructionSFTDataset, collate_sft_batch
from evaluation.evaluate_general_technical import evaluate
from model import GPTConfig,GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.checkpoint import save_checkpoint
from training.optimization import create_adamw,create_warmup_cosine_scheduler
from training.trainer import Trainer


def read(split):
    return [json.loads(l) for l in (Path('data/processed/qa_recovery')/f'{split}.jsonl').read_text(encoding='utf8').splitlines()]


def select_records(records,limits):
    selected=[]
    for source,limit in limits.items():
        selected += sorted([r for r in records if r['source']==source],key=lambda r:r['id'])[:limit]
    return selected


class ReplayBatches:
    def __init__(self,qa,wiki,*,every,pad_id,batch_size=4):
        self.qa,self.wiki,self.every,self.pad_id,self.batch_size=qa,wiki,every,pad_id,batch_size
        self.epoch=0;self.counts={}

    def __len__(self):
        n=math.ceil(len(self.qa)/self.batch_size)
        return n+n//self.every

    def __iter__(self):
        counts=Counter();self.counts=counts
        rng=random.Random(131+self.epoch)
        loader=DataLoader(self.qa,batch_size=self.batch_size,shuffle=True,
            generator=torch.Generator().manual_seed(131+self.epoch),
            collate_fn=partial(collate_sft_batch,pad_id=self.pad_id))
        for index,batch in enumerate(loader,1):
            counts['qa_targets']+=int(batch[1].ne(-100).sum());counts['qa_batches']+=1
            yield batch
            if index%self.every==0:
                replay=collate_sft_batch([self.wiki[rng.randrange(len(self.wiki))]],pad_id=self.pad_id)
                counts['replay_targets']+=int(replay[1].ne(-100).sum());counts['replay_batches']+=1
                yield replay


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='experiments/wikitext_21m/minigpt-medium_wikipedia_21m.pt')
    parser.add_argument('--output-dir',default='experiments/qa_recovery')
    parser.add_argument('--results-dir',default='evaluation/results/qa_recovery')
    parser.add_argument('--wiki-data',default='data/processed/wikitext_21m')
    parser.add_argument('--wikipedia-targets',type=int,default=21_000_000)
    parser.add_argument('--replay-every',type=int,nargs='+',default=[8,4])
    parser.add_argument('--epochs',type=int,default=4)
    args=parser.parse_args()
    if args.epochs<1 or any(n<1 for n in args.replay_every):parser.error('Epochs and replay intervals must be positive')
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.35)
    root=Path(args.output_dir);out=Path(args.results_dir)
    if root.exists() and any(root.iterdir()):raise ValueError('Preserve the existing experiment')
    root.mkdir(parents=True);out.mkdir(parents=True,exist_ok=True)
    config=GPTConfig.from_yaml('configs/medium.yaml');tokenizer=BytePairTokenizer.load('tokenizer/tokenizer.json')
    collate=partial(collate_sft_batch,pad_id=tokenizer.special_to_id['<pad>'])
    data={s:read(s) for s in ['train','validation','test']}
    manifest=json.loads(Path('data/processed/qa_recovery/manifest.json').read_text())
    for split in data:
        if sha(Path('data/processed/qa_recovery')/f'{split}.jsonl')!=manifest['split_sha256'][split]:
            raise ValueError(f'{split} data differs from prepared manifest')
    if tokenizer.vocab_size!=config.vocab_size:raise ValueError('Tokenizer/model vocabulary mismatch')
    qa=InstructionSFTDataset(data['train'],tokenizer,context_length=256)
    validation=select_records(data['validation'],{'ARC':80,'Dolly':40,'OASST':19,'authored':40})
    val_loader=DataLoader(InstructionSFTDataset(validation,tokenizer,context_length=256),batch_size=4,collate_fn=collate)
    wiki=ExactNextTokenDataset(Path(args.wiki_data)/'train.bin')
    wiki_val=DataLoader(ExactNextTokenDataset(Path(args.wiki_data)/'validation.bin'),batch_size=4,collate_fn=collate)
    source=args.source
    protocol=dict(seed=131,source=source,source_sha256=sha(source),dataset_sha256=sha('data/processed/qa_recovery/manifest.json'),
        epochs=args.epochs,learning_rate=1e-4,min_learning_rate=1e-6,warmup_updates=32,
        replay_intervals=args.replay_every,replay_sequence_length=256,wikipedia_pretraining_targets=args.wikipedia_targets,
        selection='Per-epoch QA validation loss plus penalty 0.5*max(0, wiki_loss-baseline_wiki_loss-log(1.5)); candidate comparison uses the same criterion. Test never selects settings. Final decoding greedy, 96-token maximum.',
        warning='Small bounded pilot; public answer annotations and normalized question families do not establish global semantic independence or expert-verified accuracy. Multiple-choice science is separate from open QA.')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')
    candidates=[]
    for every in protocol['replay_intervals']:
        name=f'replay_every_{every}';folder=root/name;folder.mkdir()
        random.seed(131);torch.manual_seed(131);torch.cuda.manual_seed_all(131)
        model=GPTModel(config)
        payload=torch.load(source,map_location='cpu',weights_only=False)
        if not config.matches_saved_dict(payload['model_config']):raise ValueError('Source model configuration mismatch')
        if payload.get('extra',{}).get('cumulative_wikipedia_training_targets')!=args.wikipedia_targets:
            raise ValueError('Declared Wikipedia lineage differs from source checkpoint')
        model.load_state_dict(payload['model_state_dict']);del payload
        batches=ReplayBatches(qa,wiki,every=every,pad_id=tokenizer.special_to_id['<pad>'])
        optimizer=create_adamw(model,learning_rate=1e-4,weight_decay=.01)
        scheduler=create_warmup_cosine_scheduler(optimizer,warmup_steps=32,total_steps=math.ceil(len(batches)/4)*args.epochs,min_learning_rate=1e-6)
        trainer=Trainer(model,optimizer,device='cuda',precision='bf16',scheduler=scheduler,gradient_accumulation_steps=4,
            thermal_config=dict(pause_c=62,resume_c=52,stop_c=72,poll_seconds=2.,batch_delay_seconds=.1,max_cooldown_seconds=300.,log_path=str(folder/'thermal.jsonl')))
        before=dict(qa_loss=trainer.evaluate(val_loader),wiki_loss=trainer.evaluate(wiki_val))
        (folder/'before.json').write_text(json.dumps(before,indent=2)+'\n')
        best=float('inf');history=[]
        for epoch in range(1,args.epochs+1):
            batches.epoch=epoch
            def progress(update,micro):
                if update%100==0:
                    print(f'{name} epoch {epoch}/{args.epochs}: batch {micro}/{len(batches)}, update {update}',flush=True)
                    save_checkpoint(folder/'progress.pt',model=model,optimizer=optimizer,scheduler=scheduler,scaler=trainer.scaler,
                        epoch=epoch,global_step=update,micro_batches=micro,in_epoch=True,model_config=config.to_dict())
            loss=trainer.train_epoch(batches,checkpoint_callback=progress)
            validation_loss=trainer.evaluate(val_loader);wiki_loss=trainer.evaluate(wiki_val)
            score=validation_loss+.5*max(0,wiki_loss-before['wiki_loss']-math.log(1.5))
            row=dict(epoch=epoch,train_loss=loss,qa_validation_loss=validation_loss,wiki_validation_loss=wiki_loss,
                wiki_perplexity=math.exp(wiki_loss),selection_score=score,**dict(batches.counts),**dict(trainer._last_train_stats))
            history.append(row)
            print(f'{name} epoch {epoch}: QA val={validation_loss:.4f}, Wiki PPL={math.exp(wiki_loss):.2f}, score={score:.4f}',flush=True)
            if score<best:
                best=score
                save_checkpoint(folder/'best.pt',model=model,optimizer=optimizer,scheduler=scheduler,scaler=trainer.scaler,
                    epoch=epoch,global_step=trainer.global_step,micro_batches=0,in_epoch=False,model_config=config.to_dict(),
                    extra=dict(stage='qa_recovery',qa_finetuned=True,wikipedia_pretraining_targets=args.wikipedia_targets,
                               cumulative_wikipedia_training_targets=args.wikipedia_targets,
                               replay_every=every,selection_score=score))
            record=dict(name=name,source=source,before=before,history=history,best_score=best,best_checkpoint=str(folder/'best.pt'))
            (folder/'run.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
        candidates.append(record)
        del model,optimizer,trainer,batches
        torch.cuda.empty_cache()
    selected=min(candidates,key=lambda c:c['best_score'])
    selection=dict(selected=selected['name'],checkpoint=selected['best_checkpoint'],checkpoint_sha256=sha(selected['best_checkpoint']),
        candidates=[dict(name=c['name'],score=c['best_score']) for c in candidates])
    (out/'selection_frozen.json').write_text(json.dumps(selection,indent=2)+'\n',encoding='utf8')
    (root/'run.json').write_text(json.dumps(dict(protocol=protocol,candidates=candidates,selection=selection),indent=2)+'\n',encoding='utf8')
    print('QA TRAINING COMPLETE',json.dumps(selection),flush=True)


if __name__=='__main__':main()
