"""Prepare article-disjoint, full-context SQuAD v1.1 examples for MiniGPT."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import urllib.request

from tokenizer.bpe import BytePairTokenizer

SOURCES = {
    'train': ('https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json',
              '3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955'),
    'dev': ('https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json',
            '95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9'),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_prompt(context, question):
    return f'<bos>\n<user>\nRead the reference and answer briefly.\nReference: {context}\nQuestion: {question}\n<assistant>\n'


def prepare(train_articles, dev_articles, tokenizer, *, seed=101,
            train_limit=4096, evaluation_limit=64, context_length=256,
            prompt_limit=208, answer_limit=47):
    """Keep whole passages; never locate/crop a passage using its gold answer."""
    if min(train_limit, evaluation_limit, context_length, prompt_limit, answer_limit) <= 0:
        raise ValueError('All limits must be positive')
    titles = sorted({a['title'] for a in dev_articles})
    if len(titles) < 2:
        raise ValueError('Need at least two development article titles')
    random.Random(seed).shuffle(titles)
    validation_titles = set(titles[:len(titles)//2])
    protected_titles = set(titles)
    protected_contexts = {p['context'] for a in dev_articles for p in a['paragraphs']}
    rows = {split: [] for split in ('train', 'validation', 'test')}
    counts = {split: Counter() for split in rows}
    seen_ids, seen_prompts = set(), set()
    for upstream, articles in [('dev', dev_articles), ('train', train_articles)]:
        for article in articles:
            split = ('validation' if article['title'] in validation_titles else 'test') if upstream == 'dev' else 'train'
            for paragraph in article['paragraphs']:
                context = paragraph['context']
                for qa in paragraph['qas']:
                    stats = counts[split]
                    stats['source_questions'] += 1
                    if upstream == 'train' and (article['title'] in protected_titles or context in protected_contexts):
                        stats['protected_article_or_passage'] += 1
                        continue
                    answers = list(dict.fromkeys(a['text'] for a in qa['answers'] if a['text'].strip()))
                    if not answers or any(a not in context for a in answers):
                        stats['invalid_answer'] += 1
                        continue
                    prompt = make_prompt(context, qa['question'])
                    prompt_ids = tokenizer.encode(prompt)
                    response_ids = tokenizer.encode(answers[0])
                    if len(prompt_ids) > prompt_limit:
                        stats['prompt_too_long'] += 1
                        continue
                    if len(response_ids) > answer_limit or len(prompt_ids)+len(response_ids)+1 > context_length:
                        stats['answer_or_sequence_too_long'] += 1
                        continue
                    digest = hashlib.sha256(prompt.encode()).hexdigest()
                    if qa['id'] in seen_ids or digest in seen_prompts:
                        stats['duplicate'] += 1
                        continue
                    seen_ids.add(qa['id']); seen_prompts.add(digest)
                    rows[split].append(dict(id=qa['id'], source_id=article['title'],
                        prompt=prompt, response=answers[0], answers=answers,
                        context_sha256=hashlib.sha256(context.encode()).hexdigest(),
                        answerable=True))
    for index, (split, records) in enumerate(rows.items()):
        counts[split]['eligible_full_context_examples'] = len(records)
        random.Random(seed+index).shuffle(records)
        rows[split] = records[:train_limit if split == 'train' else evaluation_limit]
        counts[split]['selected_examples'] = len(rows[split])
        if len(rows[split]) < 2:
            raise ValueError(f'Too few eligible examples in {split}')
    return rows, {split: dict(stats) for split, stats in counts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='data/processed/wikipedia_qa')
    parser.add_argument('--raw-dir', default='data/raw/squad_v1')
    parser.add_argument('--tokenizer', default='tokenizer/tokenizer.json')
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--train-limit', type=int, default=4096)
    parser.add_argument('--evaluation-limit', type=int, default=64)
    args = parser.parse_args()
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        parser.error('Output directory is not empty; preserve previous prepared data')
    raw = Path(args.raw_dir); raw.mkdir(parents=True, exist_ok=True)
    articles, provenance = {}, {}
    for split, (url, expected) in SOURCES.items():
        path = raw / f'{split}-v1.1.json'
        if not path.exists():
            request = urllib.request.Request(url, headers={'User-Agent': 'MiniGPT-educational-research/1.0'})
            with urllib.request.urlopen(request, timeout=120) as response:
                path.write_bytes(response.read())
        if sha(path) != expected:
            raise ValueError(f'Source hash mismatch: {path}; do not use modified source files')
        articles[split] = json.loads(path.read_text(encoding='utf8'))['data']
        provenance[split] = dict(url=url, sha256=expected)
    tokenizer = BytePairTokenizer.load(args.tokenizer)
    rows, counts = prepare(articles['train'], articles['dev'], tokenizer,
        seed=args.seed, train_limit=args.train_limit, evaluation_limit=args.evaluation_limit)
    out.mkdir(parents=True, exist_ok=True)
    for split, records in rows.items():
        (out/f'{split}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records), encoding='utf8')
    manifest = dict(dataset='SQuAD v1.1', license='CC BY-SA 4.0', sources=provenance,
        seed=args.seed, tokenizer_sha256=sha(args.tokenizer), context_length=256,
        prompt_limit=208, answer_limit=47,
        protocol='Whole short passages only; no gold-answer-dependent cropping. Official development articles split by title into validation/test. Training excludes their titles and exact passages. Not the full official SQuAD benchmark; historical model pretraining contamination is not audited.',
        counts=counts,
        files={split:dict(sha256=sha(out/f'{split}.jsonl'),
            ids=[r['id'] for r in records], titles=sorted({r['source_id'] for r in records})) for split,records in rows.items()})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(counts=counts,output_dir=str(out)),indent=2))


if __name__ == '__main__':
    main()
