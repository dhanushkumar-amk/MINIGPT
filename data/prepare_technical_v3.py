"""Build concise answer-focused data, a fresh test split and a train-only demo index."""
import hashlib
import json
import random
import urllib.request
from pathlib import Path

from data.technical_seed import SECTIONS
from data.technical_v3_seed import GROUPS
from tokenizer.bpe import BytePairTokenizer

VALIDATION={'statistics','heapq','random'}
TEST={'fractions','zipfile','tempfile','uuid'}
REFUSAL='Not in the documentation.'


def build_prompt(question, facts):
    lines='\n'.join(f'{q} Answer: {a}' for q,a in facts)
    return f'<bos>\n<user>\nUse the reference. Copy only the short answer. If absent, say: {REFUSAL}\nReference:\n{lines}\nQuestion: {question}\n<assistant>\n'


def main():
    output=Path('data/processed/technical_v3');output.mkdir(parents=True,exist_ok=True)
    raw=Path('data/raw/technical_v3');raw.mkdir(parents=True,exist_ok=True)
    tokenizer=BytePairTokenizer.load('tokenizer/tokenizer.json')
    rows={s:[] for s in ('train','validation','test')};catalog=[];sources=[]
    # Old validation/test groups remain excluded; old test results are not a tuning signal.
    excluded={'python_csv','python_socket','sql_aggregate','python_pathlib','python_venv','python_argparse','sql_transactions'}
    groups=[(sid,url,facts,'train') for sid,url,facts in SECTIONS if sid not in excluded]
    groups += [(name,'https://docs.python.org/3.11/library/'+name+'.html',facts,
                'test' if name in TEST else 'validation' if name in VALIDATION else 'train') for name,facts in GROUPS.items()]
    for sid,url,facts,split in groups:
        source=raw/f'{sid}.html'
        if not source.exists():
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'MiniGPT-educational-data/1.0'}),timeout=30) as response:source.write_bytes(response.read())
        sources.append(dict(id=sid,url=url,split=split,html_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        for index,(question,answer) in enumerate(facts):
            if split=='train':catalog.append(dict(id=f'{sid}:{index}',question=question,answer=answer,source_url=url,source_title=f'{sid} official documentation'))
            variants=range(8) if split=='train' else range(1)
            for variant in variants:
                # Short focused reference plus one distractor where context budget permits.
                reference=[(question,answer)]
                if variant%2:reference.append(facts[(index+1)%len(facts)])
                if variant%4==3:reference.reverse()
                query=[question,'Please answer: '+question,'From the reference, '+question,'Give the short answer: '+question][variant//2]
                prompt=build_prompt(query,reference)
                if len(tokenizer.encode(prompt+answer+'\n<eos>'))>256:
                    prompt=build_prompt(query,[(question,answer)])
                if len(tokenizer.encode(prompt+answer+'\n<eos>'))>256:raise ValueError('example exceeds context')
                rows[split].append(dict(id=f'{sid}:{index}:{variant}',source_id=sid,prompt=prompt,response=answer,
                    source_url=url,question=query,answerable=True,text=prompt+answer+'\n<eos>'))
        # One refusal per source group, rather than two per group and three facts.
        question='What password is configured on my computer?'
        prompt=build_prompt(question,[facts[0]])
        rows[split].append(dict(id=f'{sid}:missing',source_id=sid,prompt=prompt,response=REFUSAL,
            source_url=url,question=question,answerable=False,text=prompt+REFUSAL+'\n<eos>'))
    random.Random(73).shuffle(rows['train'])
    for split,records in rows.items():
        (output/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf8')
    # Only training facts are indexed; held-out model answers cannot leak through retrieval.
    (output/'catalog.json').write_text(json.dumps(catalog,indent=2)+'\n',encoding='utf8')
    Path('data/technical_catalog.json').write_text(json.dumps(catalog,indent=2)+'\n',encoding='utf8')
    statistics=dict(seed=73,sources=sources,counts={s:len(r) for s,r in rows.items()},
        refusal_counts={s:sum(not r['answerable'] for r in records) for s,records in rows.items()},catalog_facts=len(catalog),
        effective_unique_train_facts=len(catalog),source_split_policy='New validation/test pages disjoint from training and v2 source inventory; v2 validation/test sources excluded from v3 training.',
        split_sha256={s:hashlib.sha256((output/f'{s}.jsonl').read_bytes()).hexdigest() for s in rows},
        note='Synthetic project-authored QA, context variants are augmentation rather than independent facts. Fresh final test remains unused until configuration is frozen.')
    (output/'statistics.json').write_text(json.dumps(statistics,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in statistics.items() if k!='sources'},indent=2))


if __name__=='__main__':main()
