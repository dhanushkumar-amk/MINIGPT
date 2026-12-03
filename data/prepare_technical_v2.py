"""Build source-grouped technical instruction splits and primary-document corpus."""
import hashlib
import json
import random
import re
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk

from data.technical_seed import SECTIONS
from tokenizer.bpe import BytePairTokenizer


class Text(HTMLParser):
    def __init__(self):
        super().__init__();self.parts=[];self.skip=0
    def handle_starttag(self,tag,attrs):
        if tag in ('script','style'):self.skip+=1
    def handle_endtag(self,tag):
        if tag in ('script','style'):self.skip=max(0,self.skip-1)
    def handle_data(self,data):
        if not self.skip:self.parts.append(data)


def main():
    tokenizer=BytePairTokenizer.load('tokenizer/tokenizer.json')
    output=Path('data/processed/technical_v2');output.mkdir(parents=True,exist_ok=True)
    raw=Path('data/raw/technical_v2');raw.mkdir(parents=True,exist_ok=True)
    terms={'python':'https://docs.python.org/3.11/license.html','postgresql':'https://www.postgresql.org/about/licence/'}
    for name,url in terms.items():
        target=raw/f'{name}_license.html'
        if not target.exists():
            with urllib.request.urlopen(url,timeout=30) as response:target.write_bytes(response.read())
    # Group by full source page before creating paraphrases or training documents.
    validation={'python_csv','python_socket','sql_aggregate'}
    test={'python_pathlib','python_venv','python_argparse','sql_transactions'}
    records={name:[] for name in ('train','validation','test')}
    documents={name:[] for name in records};sources=[]
    refusal='The documentation does not provide enough information to answer.'
    for source,url,facts in SECTIONS:
        split='test' if source in test else 'validation' if source in validation else 'train'
        target=raw/f'{source}.html'
        if not target.exists():
            request=urllib.request.Request(url,headers={'User-Agent':'MiniGPT-educational-data-preparation/1.0'})
            with urllib.request.urlopen(request,timeout=30) as response:target.write_bytes(response.read())
        parser=Text();parser.feed(target.read_text(encoding='utf8',errors='replace'))
        text=re.sub(r'\s+',' ',' '.join(parser.parts)).strip()
        if len(text)<300:raise ValueError(f'source document unexpectedly short: {url}')
        documents[split].append(dict(text=text,source_id=source))
        sources.append(dict(id=source,url=url,split=split,html_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),access_date='2026-12-03',text_characters=len(text)))
        for index,(question,answer) in enumerate(facts):
            # Context is project-authored, precise, and intentionally concise.
            context=' '.join(a for _,a in facts)
            contexts=[context] if split!='train' else [context,answer,' '.join(reversed([a for _,a in facts]))]
            for variant,provided in enumerate(contexts):
                prefix='Answer briefly using the documentation. If it is missing, say so.'
                prompt=f'<bos>\n<user>\n{prefix}\nDocumentation: {provided}\nQuestion: {question}\n<assistant>\n'
                if len(tokenizer.encode(prompt+answer+'\n<eos>'))>256:
                    raise ValueError(f'example would truncate: {source}:{index}')
                records[split].append(dict(id=f'{source}:{index}:{variant}',source_id=source,source_url=url,
                    prompt=prompt,response=answer,answerable=True,text=prompt+answer+'\n<eos>'))
        for index,question in enumerate(['What exact version is installed on my computer?','What is the administrator password?']):
            prompt=f'<bos>\n<user>\nAnswer briefly using the documentation. If it is missing, say so.\nDocumentation: {facts[0][1]}\nQuestion: {question}\n<assistant>\n'
            records[split].append(dict(id=f'{source}:unanswerable:{index}',source_id=source,source_url=url,
                prompt=prompt,response=refusal,answerable=False,text=prompt+refusal+'\n<eos>'))
    # Only existing training QA examples may supplement the new instruction split.
    old=[json.loads(line) for line in Path('data/processed/techqa/train.jsonl').read_text(encoding='utf8').splitlines() if line]
    old=[r for r in old if len(tokenizer.encode(r['response']))<=48 and len(tokenizer.encode(r['prompt']+r['response']+'\n<eos>'))<=256]
    random.Random(42).shuffle(old)
    for record in old[:64]:
        records['train'].append({**record,'source_id':'legacy:'+record['id'],'answerable':True})
    random.Random(42).shuffle(records['train'])
    for split,rows in records.items():
        (output/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    # Replay uses only the existing training document partition and story training split.
    legacy=load_from_disk('data/processed/techqa_pretraining/dataset')
    documents['train'] += [dict(text=tokenizer.decode(tokenizer.encode(row['text'])[:4096]),source_id='legacy-training') for row in legacy['train'].select(range(min(32,len(legacy['train']))))]
    stories=load_from_disk('data/processed/tinystories/dataset')['train']
    indices=random.Random(43).sample(range(len(stories)),128)
    documents['train'] += [dict(text=row['text'],source_id='story-training-replay') for row in stories.select(indices)]
    # Randomized document order is fixed once for both training methods.
    random.Random(42).shuffle(documents['train'])
    DatasetDict({split:Dataset.from_list(rows) for split,rows in documents.items()}).save_to_disk(str(output/'documents'))
    stats=dict(seed=42,split_policy='Disjoint source pages for new train/validation/test; paraphrases never cross source groups.',
        instruction_counts={s:len(r) for s,r in records.items()},document_counts={s:len(r) for s,r in documents.items()},
        legacy_short_train_examples=min(64,len(old)),sources=sources,
        source_terms=terms,
        note='Small synthetic project-authored QA set, not expert-validated. Source HTML is local only. No exact prompt/response truncation in new teaching examples.')
    (output/'statistics.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in stats.items() if k!='sources'},indent=2))


if __name__=='__main__':main()
