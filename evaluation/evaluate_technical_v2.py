"""Thermally paced validation selection and final held-out technical evaluation."""
import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from evaluation.evaluate_generation import _words, _overlap_precision, _repeated_ngram_rate
from inference.generation import generate_text
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.lora import apply_lora
from training.thermal import ThermalGuard
from evaluation.evaluate_lm import evaluate_split
from datasets import load_from_disk


SETTINGS=[dict(temperature=0.,top_k=None,top_p=1.,repetition_penalty=1.),
          dict(temperature=.5,top_k=20,top_p=.85,repetition_penalty=1.2)]


@torch.inference_mode()
def evaluate(model,tokenizer,records,setting,guard):
    results=[];total_loss=0.;total_tokens=0
    for row in records:
        guard.check()
        prompt=tokenizer.encode(row['prompt'])
        response=tokenizer.encode(row['response'])+[tokenizer.special_to_id['<eos>']]
        ids=(prompt+response)[:model.config.context_length+1]
        inputs=torch.tensor([ids[:-1]],device='cuda');targets=torch.tensor([ids[1:]],device='cuda')
        targets[:,:len(prompt)-1]=-100
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(inputs)
            loss=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),targets.flatten(),ignore_index=-100,reduction='sum')
        total_loss+=float(loss);total_tokens+=int(targets.ne(-100).sum())
        text=generate_text(model,tokenizer,row['prompt'],max_new_tokens=48,generator=torch.Generator(device='cuda').manual_seed(42),**setting)
        words=_words(text);reference=_words(row['response'])
        normalized=lambda value:re.sub(r'\s+',' ',value.strip()).casefold()
        precision=_overlap_precision(words,reference)
        recall=_overlap_precision(reference,words)
        results.append(dict(id=row['id'],answerable=row.get('answerable',True),generated=text,reference=row['response'],
            exact_match=normalized(text)==normalized(row['response']),overlap_precision=precision,
            overlap_f1=2*precision*recall/(precision+recall) if precision+recall else 0.,
            repeated_trigram_rate=_repeated_ngram_rate(words)))
    average=lambda key:sum(row[key] for row in results)/len(results)
    refusal=[row for row in results if not row['answerable']]
    answerable=[row for row in results if row['answerable']]
    return dict(examples=len(records),answer_tokens=total_tokens,loss=total_loss/total_tokens,
        perplexity=math.exp(total_loss/total_tokens),exact_match_rate=average('exact_match'),
        mean_overlap_precision=average('overlap_precision'),mean_overlap_f1=average('overlap_f1'),
        repeated_trigram_rate=average('repeated_trigram_rate'),
        exact_refusal_rate=sum(row['exact_match'] for row in refusal)/len(refusal) if refusal else None,
        answerable_exact_match_rate=sum(row['exact_match'] for row in answerable)/len(answerable) if answerable else None,
        answerable_overlap_f1=sum(row['overlap_f1'] for row in answerable)/len(answerable) if answerable else None,
        results=results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default='evaluation/results/technical_v2')
    args=parser.parse_args();torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.35)
    output=Path(args.output_dir);output.mkdir(parents=True,exist_ok=True)
    guard=ThermalGuard(log_path='experiments/technical_v2_evaluation_thermal.jsonl',batch_delay_seconds=.1)
    tokenizer=BytePairTokenizer.load('tokenizer/tokenizer.json');config=GPTConfig.from_yaml('configs/medium.yaml')
    data={split:[json.loads(line) for line in Path(f'data/processed/technical_v2/{split}.jsonl').read_text(encoding='utf8').splitlines() if line] for split in ('validation','test')}
    candidates=[('before','experiments/quality_full/minigpt-medium_sft_checkpoint.pt'),
                ('continued','experiments/technical_v2_continuation/minigpt-medium_checkpoint.pt'),
                ('full','experiments/technical_v2_full/best_checkpoint.pt'),
                ('lora','experiments/technical_v2_lora/best_checkpoint.pt')]
    report=dict(seed=42,protocol='Source-page-held-out synthetic QA. Select decoding and model on validation only. Full test split evaluated after selection; lexical proxies are not semantic judgments.',models={})
    documents=load_from_disk('data/processed/technical_v2/documents')
    for name,path in candidates:
        print('Evaluating',name,flush=True)
        model=GPTModel(config)
        if name=='lora':apply_lora(model,rank=8,alpha=16)
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model_state_dict'])
        model.cuda().eval()
        validations=[dict(settings=setting,**evaluate(model,tokenizer,data['validation'],setting,guard)) for setting in SETTINGS]
        selected=max(validations,key=lambda row:row['mean_overlap_f1']-row['repeated_trigram_rate'])
        report['models'][name]=dict(checkpoint=path,validation_candidates=validations,selected_settings=selected['settings'],
            validation_score=selected['mean_overlap_f1']-selected['repeated_trigram_rate'],
            test=evaluate(model,tokenizer,data['test'],selected['settings'],guard))
        if name in ('before','continued'):
            handle=model.register_forward_pre_hook(lambda module,inputs: guard.check())
            try:
                report['models'][name]['document_lm']={split:evaluate_split(model,documents[split],tokenizer,
                    text_field='text',batch_size=2,max_documents=None,seed=42,device=torch.device('cuda'))
                    for split in ('validation','test')}
            finally:
                handle.remove()
        (output/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
        del model;torch.cuda.empty_cache()
    report['validation_selected_model']=max(report['models'],key=lambda name:report['models'][name]['validation_score'])
    (output/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({name:{'validation_score':row['validation_score'],'test':{k:v for k,v in row['test'].items() if k!='results'}} for name,row in report['models'].items()},indent=2))


if __name__=='__main__':main()
