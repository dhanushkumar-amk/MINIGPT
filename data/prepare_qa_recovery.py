"""Prepare bounded complete QA examples with explicit source and split identities."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import random
import re

from data.prepare_general_technical import prepare, prompt
from tokenizer.bpe import BytePairTokenizer


def question_key(text):
    return ' '.join(re.findall(r'\w+',text.casefold()))


def family(text):
    return hashlib.sha256(question_key(text).encode()).hexdigest()


def fits(row,tokenizer):
    p=tokenizer.encode(row['prompt']);a=tokenizer.encode(row['response'])
    return bool(p and a and len(p)<=224 and len(a)<=128 and len(p)+len(a)+1<=256)


def main():
    raw=Path('data/raw/qa_recovery');out=Path('data/processed/qa_recovery')
    if out.exists() and any(out.iterdir()):raise ValueError('Preserve existing data; choose a fresh run')
    tokenizer=BytePairTokenizer.load('tokenizer/tokenizer.json')
    rows={s:[] for s in ['train','validation','test']};discard=Counter()
    read=lambda path:[json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line]
    reserved=re.compile(r'\b(udp|foreign key|integration test|ssd|solid.state|authorization|interpreter|embedding|transaction|compiler|gradient descent)\b',re.I)

    def add(split,id,question,answer,source,group,task,**extra):
        row=dict(id=id,prompt=prompt(question),response=answer.strip(),source=source,source_id=group,
            question=question,task=task,evaluation_kind=task,answerable=True,**extra)
        if not fits(row,tokenizer):discard[source+':length']+=1;return
        rows[split].append(row)

    # Official ARC partitions remain separate; all multiple-choice options stay in the prompt.
    for split in ['validation','test','train']:
        for subset in ['ARC-Easy','ARC-Challenge']:
            for r in read(raw/f'{subset}_{split}.jsonl'):
                choices=r['choices']['text'];labels=r['choices']['label']
                if r['answerKey'] not in labels:continue
                answer=choices[labels.index(r['answerKey'])]
                question=r['question']+'\nChoices:\n'+'\n'.join(f'{i+1}. {a}' for i,a in enumerate(choices))
                add(split,'arc:'+r['id'],question,answer,'ARC',family(r['question']),
                    'science_multiple_choice',choices=choices)
    # Only root-level English, reviewed, rank-zero OASST responses. Do not truncate.
    for upstream in ['train','validation']:
        records=read(raw/f'oasst_{upstream}.jsonl');byid={r['message_id']:r for r in records}
        for r in records:
            if r['role']!='assistant' or r['lang']!='en' or r.get('deleted') or r.get('rank')!=0 or not r.get('review_result') or len(r['text'])>500:continue
            parent=byid.get(r['parent_id'])
            if not parent or parent['parent_id'] is not None or parent['lang']!='en' or parent.get('deleted') or len(parent['text'])>350:continue
            q=parent['text'].strip();a=r['text'].strip()
            if re.search(r'lyrics|chatgpt|openai',q+' '+a,re.I) or reserved.search(q+' '+a):continue
            split='train' if upstream=='train' else ('validation' if int(family(q)[:8],16)%2 else 'test')
            add(split,'oasst:'+r['message_id'],q,a,'OASST',family(q),'direct_qa')
    # Dolly answers with no supplied reference, bounded length and QA categories only.
    for index,r in enumerate(read('data/raw/general_technical/dolly.jsonl')):
        q=r['instruction'].strip();a=r['response'].strip()
        if r['context'].strip() or r['category'] not in ['open_qa','general_qa'] or len(q)>350 or len(a)>500:continue
        if re.search(r'lyrics|chatgpt|openai',q+' '+a,re.I) or reserved.search(q+' '+a):continue
        if 'SQL' in q and '==' in a:discard['Dolly:known_incorrect_sql']+=1;continue
        bucket=int(family(q)[:8],16)%20
        split='validation' if bucket==0 else 'test' if bucket==1 else 'train'
        add(split,f'dolly:{index}',q,a,'Dolly',family(q),'direct_qa')
    # Previously trained seeds are explicitly labelled; held-out concepts remain held out.
    seeds,_=prepare(tokenizer)
    for split,records in seeds.items():
        for r in records:
            rows[split].append({**r,'source':'authored','task':r['evaluation_kind'],
                'question':r['prompt'].split('<user>\n',1)[1].split('\n<assistant>',1)[0]})

    # Exact question families cross no source partition. External training duplicates of
    # authored eval questions are removed; seen-concept authored diagnostics are labelled.
    protected={r['source_id'] for s in ['validation','test'] for r in rows[s] if r['source']!='authored'}
    protected_questions={question_key(r['question']) for s in ['validation','test'] for r in rows[s]}
    final={s:[] for s in rows};used=set()
    for split in ['test','validation','train']:
        for r in rows[split]:
            key=(r['source'],r['source_id'])
            if r['source']!='authored':
                if split=='train' and (r['source_id'] in protected or question_key(r['question']) in protected_questions):discard['protected_training_family']+=1;continue
                if key in used:discard['duplicate_family']+=1;continue
                used.add(key)
            final[split].append(r)
    for split in final:random.Random(131).shuffle(final[split])
    out.mkdir(parents=True,exist_ok=True)
    for split,records in final.items():
        (out/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf8')
    source_files=[raw/'oasst_source.json',raw/'arc_source.json',Path('data/raw/general_technical/source.json')]
    manifest=dict(seed=131,counts={s:len(rs) for s,rs in final.items()},
        sources=[json.loads(p.read_text()) for p in source_files],
        distributions={s:dict(Counter(r['source']+':'+r['task'] for r in rs)) for s,rs in final.items()},
        discarded=dict(discard),split_sha256={s:hashlib.sha256((out/f'{s}.jsonl').read_bytes()).hexdigest() for s in final},
        protocol='Complete examples only, no answer truncation. ARC official question-ID families and OASST root conversations retained within source partitions; Dolly normalized question-hash groups split before preparation. Exact duplicate question families protected across partitions. Authored seen-fact paraphrases remain labelled. Global semantic concept overlap and historical pretraining contamination are not fully audited. Public-source annotations/review are not independent expert verification of every retained answer. Science multiple-choice results must not be called open technical QA accuracy.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
