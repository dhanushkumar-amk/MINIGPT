"""Fetch pinned public QA sources; preserve existing local raw copies."""
import json
from pathlib import Path


def dump(dataset,path):
    if path.exists():return
    with path.open('w',encoding='utf8') as stream:
        for row in dataset:stream.write(json.dumps(row,ensure_ascii=False)+'\n')


def main():
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    root=Path('data/raw/qa_recovery');root.mkdir(parents=True,exist_ok=True)
    oasst=dict(repo='OpenAssistant/oasst1',revision='fdf72ae0827c1cda404aff25b6603abec9e3399b',license='apache-2.0')
    arc=dict(repo='allenai/ai2_arc',revision='210d026faf9955653af8916fad021475a3f00453',license='cc-by-sa-4.0')
    for info in [oasst,arc]:
        metadata=root/('oasst_source.json' if info is oasst else 'arc_source.json')
        if metadata.exists() and json.loads(metadata.read_text())['revision']!=info['revision']:
            raise ValueError('Existing raw-source revision differs; preserve it in a separate directory')
        subsets=[None] if info is oasst else ['ARC-Easy','ARC-Challenge']
        for subset in subsets:
            data=load_dataset(info['repo'],subset,revision=info['revision']) if subset else load_dataset(info['repo'],revision=info['revision'])
            for split in data:dump(data[split],root/f'{subset or "oasst"}_{split}.jsonl')
        metadata.write_text(json.dumps(info),encoding='utf8')
    dolly=Path('data/raw/general_technical');dolly.mkdir(parents=True,exist_ok=True)
    revision='bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a'
    if (dolly/'source.json').exists() and json.loads((dolly/'source.json').read_text())['revision']!=revision:
        raise ValueError('Existing Dolly revision differs; preserve it in a separate directory')
    source=hf_hub_download('databricks/databricks-dolly-15k','databricks-dolly-15k.jsonl',repo_type='dataset',revision=revision)
    if not (dolly/'dolly.jsonl').exists():(dolly/'dolly.jsonl').write_bytes(Path(source).read_bytes())
    if not (dolly/'source.json').exists():
        (dolly/'source.json').write_text(json.dumps(dict(repo_id='databricks/databricks-dolly-15k',revision=revision,filename='databricks-dolly-15k.jsonl')),encoding='utf8')
    print('Pinned public sources ready under data/raw; raw data is ignored by Git.')


if __name__=='__main__':main()
