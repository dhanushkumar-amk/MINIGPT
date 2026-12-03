"""Compare direct-answer checkpoints with explicit seen/unseen diagnostics."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import torch
from torch.nn import functional as F

from data.prepare_general_technical import prompt
from inference.generation import generate_text
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.thermal import ThermalGuard


def normalized(text):
    return re.sub(r'\s+', ' ', text.strip()).casefold()


def overlap_f1(text, reference):
    words = lambda s: re.findall(r'\w+', s.casefold())
    actual, expected = words(text), words(reference)
    if not actual or not expected:
        return float(actual == expected)
    common = sum((Counter(actual) & Counter(expected)).values())
    return 2*common/(len(actual)+len(expected))


@torch.inference_mode()
def evaluate(model, tokenizer, records, guard=None):
    results = []
    total_loss = total_tokens = 0
    device = next(model.parameters()).device
    for row in records:
        if guard:
            guard.check()
        pids = tokenizer.encode(row['prompt'])
        aids = tokenizer.encode(row['response'])+[tokenizer.special_to_id['<eos>']]
        assert len(pids)+len(aids) <= model.config.context_length
        ids = torch.tensor([pids+aids], device=device)
        targets = ids[:, 1:].clone()
        targets[:, :len(pids)-1] = -100
        logits = model(ids[:, :-1])
        total_loss += float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
            targets.flatten(), ignore_index=-100, reduction='sum'))
        total_tokens += int(targets.ne(-100).sum())
        text = generate_text(model,tokenizer,row['prompt'],max_new_tokens=min(96,256-len(pids)),
                             temperature=0.,top_k=None,top_p=1.,repetition_penalty=1.)
        results.append(dict(id=row['id'],question=row['prompt'].split('<user>\n',1)[1].split('\n<assistant>',1)[0],evaluation_kind=row['evaluation_kind'],
            generated=text,reference=row['response'],exact_match=normalized(text)==normalized(row['response']),
            overlap_f1=overlap_f1(text,row['response'])))
    return dict(examples=len(results),loss=total_loss/total_tokens,perplexity=math.exp(total_loss/total_tokens),
        exact_match_rate=sum(r['exact_match'] for r in results)/len(results),
        mean_overlap_f1=sum(r['overlap_f1'] for r in results)/len(results),results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',default='experiments/general_technical_v1/best_checkpoint.pt')
    parser.add_argument('--baseline',default='experiments/technical_v3_full/best_checkpoint.pt')
    parser.add_argument('--output-dir',default='evaluation/results/general_technical_v1')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--note',default='',help='Additional limitations such as repeated diagnostic test use')
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.35)
    out = Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'benchmark.json').exists():
        parser.error('Choose a fresh output directory to preserve the original test evaluation')
    tokenizer = BytePairTokenizer.load('tokenizer/tokenizer.json')
    config = GPTConfig.from_yaml('configs/medium.yaml')
    root = Path('data/processed/general_technical_v1')
    read = lambda split:[json.loads(line) for line in (root/f'{split}.jsonl').read_text(encoding='utf8').splitlines()]
    train = read('train')
    questions = ['hi','hello','What is Python?','What is SQL?','What is an API?',
                 'What is Git?','What is Docker?','What is RAM?','What is machine learning?',
                 'What is a database?','What is HTTP?','What is JSON?',
                 'How do I parse a JSON string in Python?']
    probes = [next(r for r in train if r['prompt']==prompt(q)) for q in questions]
    probes = [{**r,'evaluation_kind':'trained_prompt_smoke_check'} for r in probes]
    groups = {'trained_prompt_checks':probes,'heldout_unseen_concepts':read('test')}
    validation = read('validation')
    groups['heldout_seen_concept_paraphrases'] = sorted(
        [r for r in validation if r['evaluation_kind']=='seen_concept_paraphrase'],key=lambda r:r['id'])[:12]
    groups['heldout_seen_intent_paraphrases'] = [r for r in validation if r['evaluation_kind']=='seen_intent_paraphrase']
    # Freeze the test protocol before loading/evaluating either checkpoint.
    frozen = dict(decoding=dict(temperature=0.,top_p=1.,top_k=None,repetition_penalty=1.,max_new_tokens=96),
        groups={k:[r['id'] for r in records] for k,records in groups.items()},
        candidate=args.candidate,baseline=args.baseline,selection='Candidate selected by training validation loss; decoding fixed, no test tuning.',
        warning='Small authored diagnostics. Seen-fact checks are not evidence of broad technical generalization. Training histories may contain related concepts.',
        additional_note=args.note)
    (out/'protocol.json').write_text(json.dumps(frozen,indent=2)+'\n',encoding='utf8')
    report=dict(protocol=frozen,device=args.device,models={})
    guard = ThermalGuard(log_path='experiments/general_technical_v1_evaluation_thermal.jsonl') if args.device=='cuda' else None
    for name,path in [('v3_baseline',args.baseline),('direct_answer',args.candidate)]:
        payload = torch.load(path,map_location='cpu',weights_only=False)
        model = GPTModel(config);model.load_state_dict(payload['model_state_dict']);model.to(args.device).eval()
        row = dict(checkpoint=path,checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),groups={})
        for group,records in groups.items():
            print(f'Evaluating {name}: {group}',flush=True)
            row['groups'][group] = evaluate(model,tokenizer,records,guard)
        report['models'][name]=row
        del model,payload
        if args.device=='cuda':torch.cuda.empty_cache()
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({name:{group:{k:v for k,v in r.items() if k!='results'} for group,r in model['groups'].items()} for name,model in report['models'].items()},indent=2))


if __name__=='__main__':
    main()
