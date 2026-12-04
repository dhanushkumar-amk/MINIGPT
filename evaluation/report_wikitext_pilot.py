"""Export the measured Wikipedia pilot without raw text or weight binaries."""
import argparse
import csv
import json
from pathlib import Path
import shutil


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir',default='experiments/wikitext_1m')
    parser.add_argument('--dataset',default='data/processed/wikitext_1m')
    parser.add_argument('--output-dir',default='evaluation/results/wikitext_1m')
    parser.add_argument('--guide',default=None,help='Optional methodology filename under docs/')
    args=parser.parse_args()
    experiment=Path(args.experiment_dir)
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    run=json.loads((experiment/'run.json').read_text(encoding='utf8'))
    data=json.loads((Path(args.dataset)/'manifest.json').read_text(encoding='utf8'))
    quota=data['splits']['train']['target_tokens']
    assert run['training']['tokens']==quota
    shutil.copyfile(experiment/'run.json',out/'run.json')
    shutil.copyfile(experiment/'protocol.json',out/'protocol.json')
    shutil.copyfile(Path(args.dataset)/'manifest.json',out/'data_manifest.json')
    thermal=[]
    for stage,filename in [('baseline','baseline_thermal.jsonl'),('training','thermal.jsonl'),('evaluation','evaluation_thermal.jsonl')]:
        for line in (experiment/filename).read_text(encoding='utf8').splitlines():
            thermal.append({'stage':stage,**json.loads(line)})
    with (out/'thermal_samples.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(thermal[0]));writer.writeheader();writer.writerows(thermal)
    sample_gaps={}
    for stage in ['baseline','training','evaluation']:
        samples=[r for r in thermal if r['stage']==stage]
        sample_gaps[stage]=max((b['monotonic_seconds']-a['monotonic_seconds'] for a,b in zip(samples,samples[1:])),default=0)
    train=run['training'];before=run['before'];after=run['after']
    summary=dict(training_target_tokens=train['tokens'],training_seconds=train['duration_seconds'],
        cumulative_wikipedia_training_targets=run['protocol'].get('cumulative_wikipedia_training_targets',quota),
        training_articles=data['splits']['train']['distinct_articles'],
        excluded_previous_training_articles=data.get('excluded_previous_training_articles',0),
        training_tokens_per_second=train['tokens_per_second'],optimizer_updates=train['optimizer_updates'],
        peak_gpu_tensor_mib=train['peak_gpu_memory_mb'],
        sampled_gpu_temperature_c=dict(minimum=min(r['temperature_c'] for r in thermal),maximum=max(r['temperature_c'] for r in thermal),samples=len(thermal),maximum_sample_gap_seconds_by_stage=sample_gaps),
        before={s:{k:v for k,v in row.items() if k!='results'} for s,row in before.items()},
        after={s:{k:v for k,v in row.items() if k!='results'} for s,row in after.items()},
        eligible_for_serving_by_frozen_rule=run['eligible_for_serving_by_frozen_rule'],
        source_checkpoint_unchanged=run['source_checkpoint_unchanged'],
        serving_checkpoint_automatically_changed=run['serving_checkpoint_automatically_changed'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    lines=[f'# {quota:,}-token Wikipedia continuation','',
        f'**Completed exactly {quota:,} additional supervised next-token training positions in one pass.**',
        'This is Wikipedia-text continuation of the existing custom MiniGPT, not a new model trained from scratch and not question-answer fine-tuning.','',
        '## Data and protocol','',
        f"Source: [Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext), `wikitext-103-raw-v1`, pinned revision `{data['revision']}`.",
        f"Training selects {data['splits']['train']['selected_paragraphs']:,} paragraphs from {data['splits']['train']['distinct_articles']} articles. It is a sample of Wikipedia-derived text, not all of Wikipedia.",
        'Each evaluation partition has 32,768 scored target tokens from its official source split. Selected held-out article titles and normalized exact paragraph hashes are excluded from training.',
        f'The existing 8,192-token tokenizer is retained. The stream stores {quota+1:,} IDs ({2*(quota+1):,} bytes as uint16), yielding exactly {quota:,} shifted targets, including boundary tokens. The final short window is trained rather than dropped.',
        'Historical pretraining overlap is not audited. The same fixed validation and test samples are scored before and after; test results do not tune the run.',
        f"Starting weights: `{run['protocol']['source_checkpoint']}`. Fresh optimizer and schedule; this is weight initialization, not exact resumption.",
        f"Cumulative Wikipedia targets in this lineage: {run['protocol'].get('cumulative_wikipedia_training_targets',quota):,}.",
        f"Earlier training articles excluded from this stage: {data.get('excluded_previous_training_articles',0)}.",'',
        '## Measured training','',
        '| Measurement | Result |','|---|---:|',
        f"| Target tokens | {train['tokens']:,} |",
        f"| Optimizer updates | {train['optimizer_updates']} |",
        f"| Training duration | {train['duration_seconds']:.2f} s |",
        f"| Training throughput | {train['tokens_per_second']:,.1f} targets/s |",
        f"| Peak allocated GPU tensor memory | {train['peak_gpu_memory_mb']:.2f} MiB |",'',
        'Training duration includes the batch pacing, thermal checks, data loading within the loop and periodic checkpoint saves. It excludes corpus preparation, before/after evaluation and the final checkpoint export. Memory is the PyTorch allocated-tensor peak during training, not total device usage.',
        f"GPU: {run.get('hardware',{}).get('gpu','not recorded')}. Settings: BF16 mixed precision, batch four, accumulation four, context 256, four CPU threads, peak LR 3e-5, {run['training_config']['warmup_steps']}-update warmup and cosine decay to 3e-6.",'',
        '## Before/after evaluation','',
        '| Partition | Before loss | After loss | Before perplexity | After perplexity |',
        '|---|---:|---:|---:|---:|']
    for split in ['validation','test']:
        a,b=before[split],after[split]
        lines.append(f"| {split} | {a['loss']:.4f} | {b['loss']:.4f} | {a['perplexity']:.2f} | {b['perplexity']:.2f} |")
    qa_before=before['trained_qa_checks'];qa_after=after['trained_qa_checks']
    lines+=['',f"Trained technical/greeting regression probes: {sum(r['exact_match'] for r in qa_before['results'])}/13 exact before; {sum(r['exact_match'] for r in qa_after['results'])}/13 after. These are known training prompts, not held-out technical accuracy.",
        'Lower encyclopedia-text perplexity does not prove factual QA ability. Raw-text continuation can reduce conversational instruction-following, so these probes are kept separate from language-model scores.','',
        '## Checkpoints and temperature','',
        f"Candidate: `{run['checkpoint']}` (local, ignored by Git). Its SHA256 is recorded in [run.json](run.json).",
        f"Source checkpoint unchanged: **{run['source_checkpoint_unchanged']}**. Serving checkpoint automatically changed: **{run['serving_checkpoint_automatically_changed']}**.",
        f"Eligible under the predeclared validation/QA preservation rule: **{run['eligible_for_serving_by_frozen_rule']}**.",
        'The existing playground checkpoint is preserved. The pilot does not automatically replace a running API model.']
    temp=summary['sampled_gpu_temperature_c']
    environment=experiment/'environment_events.json'
    if environment.exists():
        shutil.copyfile(environment,out/'environment_events.json')
        event=json.loads(environment.read_text(encoding='utf8'))
        lines+=['','### Recorded interruption','',event['observation'],event['timing_policy'],
                f"Largest thermal-reading gap in training: {sample_gaps['training']:.2f} seconds.",
                '[Recorded environment event](environment_events.json)']
    guide=args.guide or ('wikipedia_5m.md' if quota==5_000_000 else 'wikipedia_pilot.md')
    lines+=['',f"GPU temperature samples across preparation-independent evaluation/training stages: {temp['minimum']:.0f}-{temp['maximum']:.0f} C over {temp['samples']} readings. The guard pauses at 62 C, resumes at 52 C and stops at 72 C or telemetry failure. Samples may miss peaks; CPU temperature is not measured.",'',
        '## Reproducibility','',
        '- [Full run and per-probe outputs](run.json)',
        '- [Data selection, source revision and stream hashes](data_manifest.json)',
        '- [Frozen protocol](protocol.json)',
        '- [Temperature samples](thermal_samples.csv)',
        f'- [Commands and methodology](../../../docs/{guide})','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
