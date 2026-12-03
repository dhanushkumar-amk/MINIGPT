"""Export completed direct-answer experiment evidence without checkpoint binaries."""
import argparse
import csv
import json
from pathlib import Path
import shutil


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir',default='experiments/general_technical_v1')
    parser.add_argument('--output-dir',default='evaluation/results/general_technical_v1')
    args=parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    experiment = Path(args.experiment_dir)
    shutil.copyfile(experiment/'run.json',out/'training_run.json')
    shutil.copyfile('data/processed/general_technical_v1/manifest.json',out/'data_manifest.json')
    run = json.loads((out/'training_run.json').read_text(encoding='utf8'))
    benchmark = json.loads((out/'benchmark.json').read_text(encoding='utf8'))
    thermal = [json.loads(line) for line in (experiment/'thermal.jsonl').read_text(encoding='utf8').splitlines()]
    with (out/'thermal_samples.csv').open('w',encoding='utf8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(thermal[0]))
        writer.writeheader();writer.writerows(thermal)
    summary = dict(best_epoch=run['best_epoch'],completed_epochs=run['completed_epochs'],
        sampled_gpu_temperature_c=dict(minimum=min(r['temperature_c'] for r in thermal),
            maximum=max(r['temperature_c'] for r in thermal),samples=len(thermal)),
        models={name:{group:{k:v for k,v in values.items() if k!='results'} for group,values in model['groups'].items()} for name,model in benchmark['models'].items()})
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    lines=['# Direct-answer technical training results','',
        'This is a local full-SFT follow-up to v3, not a replacement for the published Hub release.',
        'The model generates answers directly from a chat question; no reference passage or catalog lookup supplies these results.','',
        '## Training','',
        f"Completed {run['completed_epochs']} bounded epochs in this phase; best validation checkpoint: epoch {run['best_epoch']}.",
        f"Starting checkpoint: `{run['pretrained_checkpoint']}`.",
        'Training uses 1,125 records with paraphrases and explicit conversation repetitions, not 1,125 independent facts.',
        'The validation set is mostly paraphrases of training facts; its loss is not a broad generalization score.','',
        '| Epoch | Training loss | Validation loss |', '|---:|---:|---:|']
    for row in run['metrics']:
        lines.append(f"| {row['epoch']} | {row['train_loss']:.4f} | {row['validation_loss']:.4f} |")
    temp=summary['sampled_gpu_temperature_c']
    lines += ['',f"Sampled GPU temperature: {temp['minimum']:.0f}-{temp['maximum']:.0f} C over {temp['samples']} readings. CPU temperature is not measured; samples may miss peaks.",'',
        '## Before/after diagnostics','',
        'Decoding is fixed to greedy generation for both checkpoints. Exact match is text agreement; F1 is lexical overlap, not expert semantic grading.',
        'Trained prompts and seen-concept paraphrases assess learned behavior, not unseen knowledge. Only eight new concepts are held out by this new dataset, and historical pretraining may contain related knowledge.','',
        '| Group | Examples | v3 exact match | New exact match | v3 F1 | New F1 |',
        '|---|---:|---:|---:|---:|---:|']
    before=summary['models']['v3_baseline'];after=summary['models']['direct_answer']
    for group in before:
        a,b=before[group],after[group]
        lines.append(f"| {group.replace('_',' ')} | {a['examples']} | {a['exact_match_rate']:.1%} | {b['exact_match_rate']:.1%} | {a['mean_overlap_f1']:.3f} | {b['mean_overlap_f1']:.3f} |")
    lines += ['',benchmark['protocol'].get('additional_note',''),'',
        '## Actual generated samples','', 'These are trained-prompt smoke checks, not held-out successes.','']
    for row in benchmark['models']['direct_answer']['groups']['trained_prompt_checks']['results']:
        lines += [f"**{row['question']}**",'',row['generated'],'']
    lines += ['## Artifacts and interpretation','',
        '- [Full per-example benchmark](benchmark.json) and [frozen evaluation protocol](protocol.json).',
        '- [Training record](training_run.json), [data manifest](data_manifest.json) and [temperature samples](thermal_samples.csv).',
        '- [Training and local startup guide](../../../docs/general_technical_training.md).','',
        'The checkpoint remains a small, narrow educational model. Reproducing trained answers does not establish reliable answers to arbitrary technical questions. No general assistant capability or production accuracy is claimed.',
        'The previous technical-v3 evaluation and published weights are preserved separately.','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
