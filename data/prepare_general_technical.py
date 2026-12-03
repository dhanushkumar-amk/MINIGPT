"""Prepare direct-answer technical SFT and explicit memorization/generalization diagnostics."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from data.general_technical_seed import CONVERSATION, FACTS
from tokenizer.bpe import BytePairTokenizer

TEST_CONCEPTS = {'udp', 'foreign_key', 'integration_test', 'ssd', 'authorization', 'interpreter', 'embedding', 'batch'}
VALIDATION_CONCEPTS = {'transaction', 'port', 'compiler', 'gradient'}
PREFIXES = ['', 'Please answer briefly: ', 'Explain simply: ', 'Technical question: ', 'Can you answer this? ', 'Give a short answer: ']


def prompt(question):
    return f'<bos>\n<user>\n{question.strip()}\n<assistant>\n'


def prepare(tokenizer, *, seed=103, catalog_path='data/technical_catalog.json'):
    rows = {s: [] for s in ('train', 'validation', 'test')}
    dropped = Counter()

    def add(split, identifier, question, answer, concept, kind):
        p = prompt(question)
        if len(tokenizer.encode(p)) > 160 or len(tokenizer.encode(p))+len(tokenizer.encode(answer))+1 > 256:
            dropped[split] += 1
            return
        rows[split].append(dict(id=identifier, prompt=p, response=answer, source_id=concept,
                               evaluation_kind=kind, answerable=True))

    for concept, question, answer in FACTS:
        if concept in TEST_CONCEPTS:
            add('test', concept, question, answer, concept, 'unseen_concept')
        elif concept in VALIDATION_CONCEPTS:
            add('validation', concept, question, answer, concept, 'unseen_concept')
        else:
            for index, prefix in enumerate(PREFIXES):
                add('train', f'{concept}:{index}', prefix+question, answer, concept, 'training')
            # This is deliberately labelled as a seen-fact paraphrase diagnostic.
            add('validation', f'{concept}:paraphrase', 'In simple terms, '+question, answer, concept, 'seen_concept_paraphrase')
    catalog = json.loads(Path(catalog_path).read_text(encoding='utf8'))
    if isinstance(catalog, dict):
        catalog = catalog.get('records', catalog.get('entries', []))
    for row in catalog:
        for index, prefix in enumerate(PREFIXES[:3]):
            add('train', f'legacy:{row["id"]}:{index}', prefix+row['question'], row['answer'], 'legacy:'+row['id'], 'previously_trained_catalog_fact')
    for concept, questions, answer in CONVERSATION:
        for index, question in enumerate(questions):
            # Explicit weighting to restore conversational behavior, not additional facts.
            for repeat in range(12):
                add('train', f'conversation:{concept}:{index}:{repeat}', question, answer, 'conversation:'+concept, 'weighted_training')
        heldout = {'greeting':'Hello MiniGPT!', 'thanks':'Many thanks!', 'identity':'What should I call you?',
                   'help':'Could you help with computing?', 'goodbye':'Bye for now!'}[concept]
        add('validation', f'conversation:{concept}:paraphrase', heldout, answer, 'conversation:'+concept, 'seen_intent_paraphrase')
    for split in rows:
        random.Random(seed).shuffle(rows[split])
    return rows, dict(dropped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='data/processed/general_technical_v1')
    args = parser.parse_args()
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        parser.error('Choose a fresh output directory')
    tokenizer = BytePairTokenizer.load('tokenizer/tokenizer.json')
    rows, dropped = prepare(tokenizer)
    out.mkdir(parents=True, exist_ok=True)
    for split, records in rows.items():
        (out/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf8')
    files = ['data/general_technical_seed.py', 'data/technical_catalog.json', 'tokenizer/tokenizer.json']
    manifest = dict(seed=103, counts={s:len(r) for s,r in rows.items()},
        kinds={s:dict(Counter(r['evaluation_kind'] for r in records)) for s,records in rows.items()},
        independent_new_technical_facts=len(FACTS), conversation_intents=len(CONVERSATION),
        dropped_for_length=dropped,
        protocol='Direct question to answer, no supplied reference. Validation mixes seen-concept paraphrases with four unseen concepts; only test measures eight held-out new concepts. Greetings are trained examples, not held-out proof of general conversation. Legacy catalog facts were previously trained in v3. No Wikipedia/SQuAD or Dolly data is used.',
        source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files},
        split_sha256={s:hashlib.sha256((out/f'{s}.jsonl').read_bytes()).hexdigest() for s in rows})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print(json.dumps(manifest,indent=2))


if __name__ == '__main__':
    main()
