"""Stream a pinned WikiText-103 snapshot into exact-budget MiniGPT token streams."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

import numpy as np
import torch
from torch.utils.data import Dataset


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ExactNextTokenDataset(Dataset):
    """Include the short last window so every requested target is trained once."""
    def __init__(self, path, *, context_length=256):
        if context_length < 1:
            raise ValueError('context_length must be positive')
        self.tokens = np.memmap(path,mode='r',dtype='<u2')
        if len(self.tokens)<2:
            raise ValueError('Need an input token and at least one target')
        self.context_length=context_length

    def __len__(self):
        return (len(self.tokens)-1+self.context_length-1)//self.context_length

    def __getitem__(self,index):
        if index<0 or index>=len(self):raise IndexError(index)
        start=index*self.context_length
        end=min(start+self.context_length,len(self.tokens)-1)
        return (torch.tensor(self.tokens[start:end].astype(np.int64)),
                torch.tensor(self.tokens[start+1:end+1].astype(np.int64)))


def paragraphs(rows):
    title=None
    for index,row in enumerate(rows):
        text=unicodedata.normalize('NFC',row['text'])
        text=re.sub(r'\s+',' ',text).strip()
        heading=re.fullmatch(r'=\s+([^=].*?)\s+=',text)
        if heading:
            title=heading.group(1)
            continue
        if not title or text.startswith('=') or len(text)<80:
            continue
        text=text.replace(' @-@ ','-').replace(' @,@ ', ',').replace(' @.@ ', '.')
        yield dict(text=text,article=title,row_index=index,
                   text_sha256=hashlib.sha256(text.encode()).hexdigest())


def buffered_shuffle(rows, *, seed, buffer_size=4096):
    rng=random.Random(seed)
    iterator=iter(rows)
    buffer=[]
    for _ in range(buffer_size):
        try:buffer.append(next(iterator))
        except StopIteration:break
    for row in iterator:
        index=rng.randrange(len(buffer))
        yield buffer[index]
        buffer[index]=row
    rng.shuffle(buffer)
    yield from buffer


def write_budget(rows, tokenizer, path, *, target_tokens, protected_articles=None, seen_hashes=None):
    if target_tokens<1:raise ValueError('target_tokens must be positive')
    protected_articles=protected_articles or set()
    if seen_hashes is None:seen_hashes=set()
    path=Path(path);written=0;selected=[];skipped=0
    with path.open('wb') as stream:
        for row in rows:
            if row['article'].casefold() in protected_articles or row['text_sha256'] in seen_hashes:
                skipped+=1
                continue
            ids=tokenizer.encode(row['text'],add_bos=True,add_eos=True)
            kept=ids[:target_tokens+1-written]
            stream.write(np.asarray(kept,dtype='<u2').tobytes())
            written+=len(kept)
            seen_hashes.add(row['text_sha256'])
            selected.append(dict(article=row['article'],row_index=row['row_index'],
                text_sha256=row['text_sha256'],stream_tokens=len(kept),
                clipped_at_budget=len(kept)<len(ids)))
            if written==target_tokens+1:break
    if written!=target_tokens+1:
        raise ValueError(f'Corpus exhausted: {written-1} targets available, wanted {target_tokens}')
    return dict(target_tokens=target_tokens,stored_token_ids=written,sha256=sha(path),
        selected_paragraphs=len(selected),distinct_articles=len({r['article'] for r in selected}),
        skipped_protected_or_duplicate=skipped,selection=selected)


def load_training_exclusions(paths, *, revision, tokenizer_sha256):
    articles=set();hashes=set();sources=[]
    for filename in paths:
        previous=json.loads(Path(filename).read_text(encoding='utf8'))
        if previous['revision']!=revision or previous['tokenizer_sha256']!=tokenizer_sha256:
            raise ValueError('Previous corpus revision/tokenizer differs; preserve a common data lineage')
        selected=previous['splits']['train']['selection']
        articles.update(row['article'].casefold() for row in selected)
        hashes.update(row['text_sha256'] for row in selected)
        sources.append(dict(path=str(filename),sha256=sha(filename)))
    return articles,hashes,sources


def main():
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from tokenizer.bpe import BytePairTokenizer
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default='data/processed/wikitext_1m')
    parser.add_argument('--train-tokens',type=int,default=1_000_000)
    parser.add_argument('--evaluation-tokens',type=int,default=32_768)
    parser.add_argument('--revision',default=None)
    parser.add_argument('--exclude-training-manifest',action='append',default=[],
                        help='Exclude an earlier stage; repeat this option for all ancestors')
    args=parser.parse_args()
    out=Path(args.output_dir)
    if out.exists() and any(out.iterdir()):parser.error('Use a fresh output directory')
    tokenizer=BytePairTokenizer.load('tokenizer/tokenizer.json')
    if tokenizer.vocab_size>65536:raise ValueError('This stream format requires uint16 vocabulary IDs')
    revision=args.revision or HfApi().dataset_info('Salesforce/wikitext').sha
    previous_articles,previous_hashes,exclusion_sources=load_training_exclusions(
        args.exclude_training_manifest,revision=revision,tokenizer_sha256=sha('tokenizer/tokenizer.json'))
    out.mkdir(parents=True,exist_ok=True)
    seen=set();protected=set();splits={}
    # Protect the selected held-out articles and paragraphs before preparing train.
    for index,split in enumerate(['validation','test','train']):
        if split=='train':
            protected.update(previous_articles)
            seen.update(previous_hashes)
        print(f'Preparing {split} from revision {revision}',flush=True)
        source=load_dataset('Salesforce/wikitext','wikitext-103-raw-v1',split=split,
                            revision=revision,streaming=True)
        source_iterator=iter(source)
        docs=buffered_shuffle(paragraphs(source_iterator),seed=107+index)
        try:
            stats=write_budget(docs,tokenizer,out/f'{split}.bin',
                target_tokens=args.train_tokens if split=='train' else args.evaluation_tokens,
                protected_articles=protected,seen_hashes=seen)
        finally:
            # Close network-backed iterators while HTTP clients are still alive.
            docs.close()
            close=getattr(source_iterator,'close',None)
            if close:close()
        splits[split]=stats
        if split!='train':protected.update(r['article'].casefold() for r in stats['selection'])
        print(f"{split}: {stats['target_tokens']:,} targets, {stats['selected_paragraphs']} paragraphs, {stats['distinct_articles']} articles",flush=True)
    manifest=dict(dataset='Salesforce/wikitext',configuration='wikitext-103-raw-v1',revision=revision,
        dataset_url='https://huggingface.co/datasets/Salesforce/wikitext',
        source_license_tags=['cc-by-sa-3.0','gfdl'],seed=107,shuffle_buffer_paragraphs=4096,
        tokenizer_sha256=sha('tokenizer/tokenizer.json'),dtype='<u2',context_length=256,
        excluded_training_manifest=args.exclude_training_manifest[0] if len(args.exclude_training_manifest)==1 else None,
        excluded_training_manifest_sha256=exclusion_sources[0]['sha256'] if len(exclusion_sources)==1 else None,
        excluded_training_manifests=exclusion_sources,
        excluded_previous_training_articles=len(previous_articles),
        protocol='Official source partitions; selected held-out titles and normalized exact paragraph hashes excluded from train. When an earlier training manifest is provided, its training articles/paragraphs are excluded from this stage. NFC/whitespace normalization and WikiText punctuation restoration. Target-token quota counts supervised next-token positions, including boundary tokens. Final window is retained. No instruction QA is mixed into this quota. Historical pretraining overlap is not audited.',
        splits=splits)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print('Prepared manifest:',out/'manifest.json',flush=True)


if __name__=='__main__':main()
