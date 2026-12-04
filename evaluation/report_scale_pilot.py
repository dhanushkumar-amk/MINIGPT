"""Export measured scaling gates with plots, provenance and explicit quality limits."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir',default='experiments/minigpt_125m')
    parser.add_argument('--results-dir',default='evaluation/results/minigpt_125m')
    args=parser.parse_args()
    root,out=Path(args.experiment_dir),Path(args.results_dir)
    records={s:json.loads((out/f'{s}.json').read_text()) for s in ['memory','overfit','pretrain']}
    if not all(r['passed'] for r in records.values()):raise ValueError('All staged gates must pass')
    if len({r['initial_weights_digest'] for r in records.values()})!=1:raise ValueError('Fresh initialization differs between stages')
    thermal=[];gaps={}
    for stage in records:
        samples=[json.loads(l) for l in (root/f'{stage}_thermal.jsonl').read_text().splitlines()]
        gaps[stage]=max((b['monotonic_seconds']-a['monotonic_seconds'] for a,b in zip(samples,samples[1:])),default=0.)
        thermal.extend(dict(stage=stage,**r) for r in samples)
    with (out/'thermal_samples.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(thermal[0]));writer.writeheader();writer.writerows(thermal)
    memory,overfit,pilot=(records[s] for s in records)
    summary=dict(parameters=pilot['parameters'],gates={s:r['passed'] for s,r in records.items()},
        overfit_final=overfit['history'][-1],pilot_training=pilot['training'],before=pilot['before'],after=pilot['after'],
        checkpoint=pilot['checkpoint'],checkpoint_sha256=pilot['checkpoint_sha256'],
        temperatures=dict(minimum=min(r['temperature_c'] for r in thermal),maximum=max(r['temperature_c'] for r in thermal),samples=len(thermal),maximum_sample_gap_seconds_by_stage=gaps),
        cumulative_wikipedia_training_targets=pilot['cumulative_wikipedia_training_targets'],qa_finetuned=False,
        serving_changed=False,scope='New random-initialized larger model; infrastructure and learning pilot only. No inherited 31M training or general-answer quality claim.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.style.context('seaborn-v0_8-whitegrid'):
        fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        history=overfit['history']
        axes[0].plot([0]+[r['update'] for r in history],[overfit['before_loss']]+[r['evaluation_loss'] for r in history],marker='o')
        axes[0].set(title='Memorization diagnostic: one training window',xlabel='Optimizer update',ylabel='Evaluation cross entropy')
        labels=['Validation','Test (fixed diagnostic)'];x=[0,1];width=.35
        axes[1].bar([i-width/2 for i in x],[pilot['before'][s]['loss'] for s in ['validation','test']],width,label='Random initialization')
        axes[1].bar([i+width/2 for i in x],[pilot['after'][s]['loss'] for s in ['validation','test']],width,label='After bounded pilot')
        axes[1].set(xticks=x,xticklabels=labels,title='Wikipedia text prediction',ylabel='Cross entropy (lower is better)')
        axes[1].legend(fontsize=8)
        fig.suptitle('124.7M-parameter pipeline check; not a QA accuracy benchmark',fontsize=11)
        fig.savefig(out/'learning_checks.png',dpi=180);plt.close(fig)
    final=overfit['history'][-1];temp=summary['temperatures']
    lines=['# 125M MiniGPT: staged training pilot','','**All three gates passed: real GPU updates, deliberate memorization, and bounded pretraining with improved validation loss.**',
        '**This is not a generally useful or QA-trained model.** The existing 13.9M QA playground remains the selected serving model.','',
        '## Architecture and initialization','',
        f"Actual module and analytical count: **{pilot['parameters']:,} parameters**. Twelve blocks, hidden width 896, fourteen attention heads (64 dimensions each), feed-forward width 3,648, vocabulary 8,192 and context 256. Learned positions, LayerNorm, GELU, tied embeddings and SDPA.",
        'Each stage starts from the same seeded random weights, verified by an ordered parameter-name/shape/byte digest. Memory-test and memorization updates are discarded before the real pilot. No old 13.9M checkpoint is loaded; its 31M training count is not inherited.',
        'Training uses the existing WikiText training stream prefix and tokenizer. Validation and test use separate official source partitions, each bounded to 8,192 targets. They overlap historical evaluation data used for the older model and are repeated project diagnostics, not newly collected untouched benchmarks.',
        'The token budget, optimizer and checks were fixed before this run; test results do not tune the pilot.','',
        '![Memorization and pilot loss measurements](learning_checks.png)','',
        '## Measured gates','',
        '| Gate | Measurement | Result |','|---|---|---|',
        f"| GPU memory/update smoke | {memory['optimizer_updates']} BF16 batch-one updates; peak allocated GPU tensors {memory['training']['peak_gpu_memory_mb']:.2f} MiB; peak reserved {memory['peak_reserved_mib']:.2f} MiB | Passed |",
        f"| One-window memorization | Loss {overfit['before_loss']:.4f} to {final['evaluation_loss']:.4f}; token accuracy {final['token_accuracy']:.2%} after {final['update']} updates | Passed |",
        f"| Fresh pretraining pilot | Exactly {pilot['training']['tokens']:,} targets; {pilot['optimizer_updates']} optimizer updates; validation loss improved | Passed |",'',
        'Memorization accuracy is teacher-forced next-token accuracy on the exact training window. It is not held-out QA accuracy. The generated continuation and reference are preserved in overfit.json.','',
        '## Pretraining results','',
        '| Split | Before loss | After loss | Before perplexity | After perplexity |','|---|---:|---:|---:|---:|']
    for split in ['validation','test']:
        a,b=pilot['before'][split],pilot['after'][split]
        lines.append(f"| {split} | {a['loss']:.4f} | {b['loss']:.4f} | {a['perplexity']:.2f} | {b['perplexity']:.2f} |")
    stats=pilot['training']
    lines+=['',f"Pilot loop: **{stats['duration_seconds']:.2f} seconds**, **{stats['tokens_per_second']:.1f} targets/s**, **{stats['peak_gpu_memory_mb']:.2f} MiB peak allocated GPU tensors**.",
        'Duration includes data iteration, 150-ms batch pacing, thermal checks and periodic checkpoint saves; excludes data selection, before/after evaluation and final export. GPU allocation is not total device usage. All stages use microbatch one; pilot accumulation eight gives 2,048 supervised targets per full optimizer update.',
        f"Hardware: {pilot['hardware']['gpu']}; PyTorch {pilot['hardware']['pytorch']}; CUDA {pilot['hardware']['cuda']}. Peak pilot LR 3e-4, 16-update warmup, cosine decay to 3e-5, weight decay 0.1, seed 223. AdamW foreach is disabled to reduce temporary workspace.",'',
        f"GPU samples ranged **{temp['minimum']:.0f}-{temp['maximum']:.0f} C** over {temp['samples']} readings. Samples can miss peaks; CPU temperature is not measured. The guard pauses at 62 C, resumes at 52 C and stops at 72 C or telemetry failure.",'',
        '## Artifacts and limits','',
        f"Local checkpoint: `{pilot['checkpoint']}`. SHA256: `{pilot['checkpoint_sha256']}`. It includes optimizer/scheduler/RNG state but this staged runner does not implement exact interrupted-run resumption; it preserves existing experiment directories.",
        'The model has only this pilot training history. It has not received QA adaptation, has no established unseen-question accuracy, and has not been selected for the playground or published to Hugging Face. Its loss cannot be fairly compared with the older model trained on a different history and evaluation budget.',
        'The next experiment should extend pretraining under a separately declared budget, followed by QA adaptation and fresh quality checks; passing this infrastructure pilot does not authorize a quality claim.','',
        '- [Frozen protocol](protocol.json), [selected data hashes and budgets](data_selection.json)',
        '- [Memory check](memory.json), [memorization trace and example](overfit.json), [pilot measurements](pretrain.json)',
        '- [Summary](summary.json) and [thermal samples](thermal_samples.csv)',
        '- [Local verification](verification.json) and [full regression JUnit results](tests.xml)',
        '- [Configuration and reproduction](../../../docs/scaling_125m.md)','']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
