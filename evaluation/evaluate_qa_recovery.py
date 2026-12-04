"""Frozen stratified QA diagnostics after validation-only candidate selection."""
import argparse
import json
import math
from pathlib import Path
import re

import torch
from torch.nn import functional as F

from data.prepare_wikitext_pilot import sha
from evaluation.evaluate_general_technical import evaluate
from evaluation.evaluate_generation import _repeated_ngram_rate
from model import GPTConfig,GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.qa_recovery import read,select_records
from training.wikitext_pilot import trained_probes
from training.thermal import ThermalGuard


@torch.inference_mode()
def choice_accuracy(model,tokenizer,records,guard):
    rows=[]
    for row in records:
        if row['source']!='ARC':continue
        ids=tokenizer.encode(row['prompt']);choices=row['choices']
        encoded=[tokenizer.encode(a)+[tokenizer.special_to_id['<eos>']] for a in choices]
        if any(len(ids)+len(a)>256 for a in encoded):continue
        guard.check();scores=[]
        for answer in encoded:
            full=torch.tensor([ids+answer],device='cuda');target=full[:,1:].clone();target[:,:len(ids)-1]=-100
            logits=model(full[:,:-1])
            score=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),target.flatten(),ignore_index=-100)
            scores.append(float(score))
        selected=choices[min(range(len(scores)),key=lambda i:scores[i])]
        rows.append(dict(id=row['id'],selected=selected,reference=row['response'],correct=selected==row['response'],scores=scores))
    return dict(eligible_examples=len(rows),accuracy=sum(r['correct'] for r in rows)/len(rows) if rows else None,
        method='Mean conditional NLL of each complete choice, including EOS; not free-generation accuracy.',results=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default='evaluation/results/qa_recovery')
    parser.add_argument('--experiment-dir',default='experiments/qa_recovery')
    parser.add_argument('--baseline',default='experiments/wikitext_21m/minigpt-medium_wikipedia_21m.pt')
    parser.add_argument('--note',default='')
    args=parser.parse_args()
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.35)
    out=Path(args.output_dir)
    if (out/'benchmark.json').exists():raise ValueError('Preserve original test results')
    selection=json.loads((out/'selection_frozen.json').read_text())
    tokenizer=BytePairTokenizer.load('tokenizer/tokenizer.json');config=GPTConfig.from_yaml('configs/medium.yaml')
    test=[r for r in read('test') if len(tokenizer.encode(r['response']))<=96]
    selected=select_records(test,{'ARC':40,'Dolly':24,'OASST':8,'authored':8})
    groups={
        'known_prompt_checks':trained_probes(),
        'science_multiple_choice_generation':[r for r in selected if r['source']=='ARC'],
        'public_direct_qa':[r for r in selected if r['source'] in ['Dolly','OASST']],
        'authored_repeated_holdout_diagnostics':[r for r in selected if r['source']=='authored'],
    }
    protocol=dict(selection=selection,test_ids={name:[r['id'] for r in rows] for name,rows in groups.items()},
        decoding=dict(temperature=0.,top_p=1.,repetition_penalty=1.,max_new_tokens=96),
        warning='Stratified small diagnostics, not full ARC or general technical accuracy. Public annotations not independently expert-verified; historical/global semantic overlap unaudited. Existing authored diagnostics were used in earlier experiments. No test-based hyperparameter selection.',additional_note=args.note)
    (out/'test_frozen.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')
    report=dict(protocol=protocol,models={})
    guard=ThermalGuard(log_path=str(Path(args.experiment_dir)/'evaluation_thermal.jsonl'))
    sources={'wiki_source':args.baseline,
        'earlier_narrow_qa':'experiments/general_technical_refined/best_checkpoint.pt',
        'selected_qa':selection['checkpoint']}
    for name,path in sources.items():
        model=GPTModel(config)
        payload=torch.load(path,map_location='cpu',weights_only=False);model.load_state_dict(payload['model_state_dict']);del payload
        model.cuda().eval();scores={}
        for group,rows in groups.items():
            print(f'Evaluating {name}: {group} ({len(rows)})',flush=True)
            scores[group]=evaluate(model,tokenizer,rows,guard)
            for r in scores[group]['results']:
                r['repeated_trigram_rate']=_repeated_ngram_rate(re.findall(r'\w+',r['generated'].casefold()))
            scores[group]['repeated_trigram_rate']=sum(r['repeated_trigram_rate'] for r in scores[group]['results'])/len(rows)
        scores['science_choice_ranking']=choice_accuracy(model,tokenizer,selected,guard)
        report['models'][name]=dict(checkpoint=path,checkpoint_sha256=sha(path),groups=scores)
        (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
        del model;torch.cuda.empty_cache()
    review=[]
    answers=report['models']['selected_qa']['groups']
    for group in ['public_direct_qa','authored_repeated_holdout_diagnostics']:
        review += [dict(group=group,**r,semantic_judgment='pending',reason='') for r in answers[group]['results'][:12]]
    (out/'semantic_review.json').write_text(json.dumps(dict(protocol='Small manual review against supplied reference; no claim of independent subject-matter expertise.',records=review),indent=2)+'\n',encoding='utf8')
    print(json.dumps({name:{g:{k:v for k,v in values.items() if k!='results'} for g,values in m['groups'].items()} for name,m in report['models'].items()},indent=2))


if __name__=='__main__':main()
