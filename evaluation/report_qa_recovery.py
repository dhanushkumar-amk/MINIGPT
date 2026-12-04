"""Export QA/replay evidence without raw training data or weight binaries."""
import argparse
import json
from pathlib import Path
import shutil
import csv


def plot_results(out, run, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with plt.style.context('seaborn-v0_8-whitegrid'):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
        for candidate in run['candidates']:
            rows = candidate['history']
            label = candidate['name'].replace('replay_every_', 'Replay every ')
            axes[0].plot([0]+[r['epoch'] for r in rows],
                         [candidate['before']['qa_loss']]+[r['qa_validation_loss'] for r in rows], marker='o', label=label)
            import math
            axes[1].plot([0]+[r['epoch'] for r in rows],
                         [math.exp(candidate['before']['wiki_loss'])]+[r['wiki_perplexity'] for r in rows], marker='o', label=label)
        axes[0].set(title='Answer-only validation loss', xlabel='QA epoch', ylabel='Cross entropy (lower is better)')
        axes[1].set(title='Wikipedia retention', xlabel='QA epoch', ylabel='Perplexity (lower is better)')
        axes[0].legend(fontsize=8)
        fig.savefig(out/'training_comparison.png', dpi=180)
        plt.close(fig)
        groups = ['known_prompt_checks', 'public_direct_qa', 'authored_repeated_holdout_diagnostics']
        labels = ['Known training prompts', 'Public direct QA', 'Repeated authored diagnostics']
        fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
        names = list(summary['models'])
        width = .24
        for i, name in enumerate(names):
            ax.bar([x+(i-1)*width for x in range(len(groups))],
                   [summary['models'][name][g]['mean_overlap_f1'] for g in groups],
                   width, label=name.replace('_', ' '))
        ax.set(xticks=range(len(groups)), xticklabels=labels, ylim=(0, 1),
               ylabel='Lexical overlap F1 (not semantic accuracy)', title='Frozen small diagnostic groups')
        ax.legend(fontsize=8)
        fig.savefig(out/'answer_comparison.png', dpi=180)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir',default='experiments/qa_recovery')
    parser.add_argument('--output-dir',default='evaluation/results/qa_recovery')
    args=parser.parse_args()
    out=Path(args.output_dir);root=Path(args.experiment_dir)
    run=json.loads((root/'run.json').read_text())
    benchmark=json.loads((out/'benchmark.json').read_text())
    selection=json.loads((out/'selection_frozen.json').read_text())
    pretraining_targets=run['protocol'].get('wikipedia_pretraining_targets',21_000_000)
    review=json.loads((out/'semantic_review.json').read_text())
    if any(r['semantic_judgment']=='pending' for r in review['records']):raise ValueError('Complete the explicit semantic review first')
    shutil.copyfile(root/'run.json',out/'training_runs.json')
    shutil.copyfile('data/processed/qa_recovery/manifest.json',out/'data_manifest.json')
    thermal=[]
    for candidate in run['candidates']:
        path=root/candidate['name']/'thermal.jsonl'
        for line in path.read_text().splitlines():thermal.append(dict(stage=candidate['name'],**json.loads(line)))
    for stage,filename in [('validation_generation','validation_generation_thermal.jsonl'),('test','evaluation_thermal.jsonl')]:
        for line in (root/filename).read_text().splitlines():thermal.append(dict(stage=stage,**json.loads(line)))
    with (out/'thermal_samples.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(thermal[0]));writer.writeheader();writer.writerows(thermal)
    sample_gaps = {}
    for stage in sorted({r['stage'] for r in thermal}):
        rows = [r for r in thermal if r['stage'] == stage]
        sample_gaps[stage] = max((b['monotonic_seconds']-a['monotonic_seconds'] for a,b in zip(rows, rows[1:])), default=0)
    summary=dict(selection=selection,models={name:{group:{k:v for k,v in values.items() if k!='results'} for group,values in m['groups'].items()} for name,m in benchmark['models'].items()},
        temperatures=dict(minimum=min(r['temperature_c'] for r in thermal),maximum=max(r['temperature_c'] for r in thermal),samples=len(thermal),maximum_sample_gap_seconds_by_stage=sample_gaps),
        semantic_review_counts={label:sum(r['semantic_judgment']==label for r in review['records']) for label in sorted({r['semantic_judgment'] for r in review['records']})})
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    plot_results(out, run, summary)
    lines=['# QA recovery with Wikipedia replay: measured results','',
        f"This bounded full-SFT stage evaluates {len(run['candidates'])} replay candidate(s) starting from the {pretraining_targets:,}-target Wikipedia model. It does not establish a generally reliable technical assistant.",'',
        '## Data and selection','',
        'Training contains 7,381 records: 3,211 ARC science multiple-choice, 2,583 short Dolly direct answers, 462 short reviewed OASST answers and 1,125 authored/weighted legacy records. The latter contain repetitions and paraphrases. The public annotations were not all independently expert-verified.',
        'Full examples fit 256 tokens. External question families are separated, but global semantic independence and historical contamination are not fully audited. Science-choice tasks, open QA and known-prompt checks are distinct.',
        f"Selected candidate: **{selection['selected']}**. Retention eligibility: **{selection['retention_eligible']}**.",
        'Per-epoch checkpoints use QA validation loss with a Wikipedia retention penalty. Replay mixture selection then uses free-running validation overlap/repetition and retention bounds before final test evaluation. The earlier likelihood-only candidate comparison is preserved separately.','',
        '![Validation loss and Wikipedia retention](training_comparison.png)','',
        '| Candidate | Epoch | QA validation loss | Wiki PPL | QA targets | Replay targets | Training seconds |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for candidate in run['candidates']:
        for row in candidate['history']:
            lines.append(f"| {candidate['name']} | {row['epoch']} | {row['qa_validation_loss']:.4f} | {row['wiki_perplexity']:.2f} | {row['qa_targets']:,} | {row['replay_targets']:,} | {row['duration_seconds']:.2f} |")
    lines+=['','QA loss is answer-only; replay uses full next-token targets. The measured target mixture differs from the batch interval. These QA/replay targets are separate from the requested additional 10M raw-text continuation.','',
        '## Frozen test diagnostics','',
        'Exact match is strict text agreement; F1 is lexical overlap. Repetition is repeated word-trigram rate. None is a substitute for semantic correctness. The same frozen small groups are compared across all three models.','',
        '![Lexical overlap by diagnostic group](answer_comparison.png)','',
        '| Model | Group | Examples | Exact match | F1 | Repetition |',
        '|---|---|---:|---:|---:|---:|']
    for name,model in benchmark['models'].items():
        for group,r in model['groups'].items():
            if group=='science_choice_ranking':continue
            lines.append(f"| {name} | {group} | {r['examples']} | {r['exact_match_rate']:.1%} | {r['mean_overlap_f1']:.3f} | {r['repeated_trigram_rate']:.3f} |")
    lines+=['','### Science-choice ranking','',
        'Ranking is the lowest mean conditional NLL across complete options, including EOS. This is not free-generation or open technical QA accuracy; options exceeding the context are excluded.','',
        '| Model | Eligible examples | Choice-ranking accuracy |','|---|---:|---:|']
    for name,model in benchmark['models'].items():
        r=model['groups']['science_choice_ranking'];lines.append(f"| {name} | {r['eligible_examples']} | {r['accuracy']:.1%} |")
    lines+=['','## Semantic review','',review['protocol'],'',
        '| Source group | Question | Judgment | Reason |','|---|---|---|---|']
    escape=lambda text:str(text).replace('|','/').replace('\n',' ')
    for row in review['records']:
        lines.append(f"| {row['group']} | {escape(row['question'])} | {row['semantic_judgment']} | {escape(row['reason'])} |")
    temp=summary['temperatures']
    largest_gap = max(sample_gaps.values())
    lines+=['','## Limits, artifacts and next stage','',
        f"Sampled GPU temperatures: {temp['minimum']:.0f}-{temp['maximum']:.0f} C over {temp['samples']} readings. CPU temperature is unmeasured; samples can miss peaks.",
        f"Largest interval between thermal readings within a stage: {largest_gap:.2f} seconds. Recorded training durations include elapsed time inside the loop; long gaps are retained, not removed to improve throughput. The logs alone do not establish the cause of a long gap.",
        'The guard pauses at 62 C, resumes at 52 C and stops at 72 C or telemetry failure. All checkpoints and the existing serving weights remain preserved.',
        ('The next requested 10M Wikipedia targets continue the separate raw-text branch from 21M to 31M, preserving this QA pilot.' if pretraining_targets==21_000_000 else 'This final QA adaptation follows the 31M raw-text continuation using the replay recipe selected by the earlier validation-only pilot. All earlier checkpoints are preserved.'),
        benchmark['protocol'].get('additional_note',''),'',
        '- [Full generated answers and scores](benchmark.json)',
        '- [Validation-generation comparison](validation_generation.json)',
        '- [Frozen selection](selection_frozen.json) and [test protocol](test_frozen.json)',
        '- [Semantic review with actual outputs](semantic_review.json)',
        '- [Training records](training_runs.json), [data provenance](data_manifest.json), [thermal samples](thermal_samples.csv)',
        '- [Methods and reproduction](../../../docs/qa_recovery.md)','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
