"""Assemble training, dataset, evaluation and thermal evidence for technical v2."""
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path


def main():
    output=Path('evaluation/results/technical_v2');output.mkdir(parents=True,exist_ok=True)
    data=Path('data/processed/technical_v2')
    statistics=json.loads((data/'statistics.json').read_text(encoding='utf8'))
    statistics['split_sha256']={split:hashlib.sha256((data/f'{split}.jsonl').read_bytes()).hexdigest() for split in ('train','validation','test')}
    (output/'data_manifest.json').write_text(json.dumps(statistics,indent=2)+'\n',encoding='utf8')
    runs={}
    thermals={}
    thermal_samples=[]
    for stage in ('continuation','full','lora'):
        folder=Path(f'experiments/technical_v2_{stage}')
        runs[stage]=json.loads((folder/'run.json').read_text(encoding='utf8'))
        records=[json.loads(line) for line in (folder/'thermal.jsonl').read_text().splitlines() if line]
        thermal_samples.extend(dict(stage=stage,**record) for record in records)
        thermals[stage]=dict(samples=len(records),minimum_c=min(r['temperature_c'] for r in records),
            maximum_c=max(r['temperature_c'] for r in records),max_observed_gpu_memory_mib=max(r['memory_mib'] for r in records))
    path=Path('experiments/technical_v2_evaluation_thermal.jsonl')
    if path.exists():
        records=[json.loads(line) for line in path.read_text().splitlines() if line]
        thermal_samples.extend(dict(stage='evaluation',**record) for record in records)
        thermals['evaluation']=dict(samples=len(records),minimum_c=min(r['temperature_c'] for r in records),maximum_c=max(r['temperature_c'] for r in records),max_observed_gpu_memory_mib=max(r['memory_mib'] for r in records))
    (output/'training_runs.json').write_text(json.dumps(runs,indent=2)+'\n',encoding='utf8')
    (output/'thermal_summary.json').write_text(json.dumps(thermals,indent=2)+'\n',encoding='utf8')
    with (output/'thermal_samples.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(thermal_samples[0]));writer.writeheader();writer.writerows(thermal_samples)
    benchmark=json.loads((output/'benchmark.json').read_text(encoding='utf8'))
    rows=[]
    for name,row in benchmark['models'].items():
        result=row['test']
        rows.append(dict(model=name,validation_score=row['validation_score'],
            **{key:value for key,value in result.items() if key!='results'}))
    with (output/'quality.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Technical v2 training run','','Date: 2026-12-03. RTX 3050; medium 13.9M-parameter model; seed 42.','',
        '## Dataset and protocol','',
        'Twenty primary documentation source pages were assigned to disjoint training/validation/test groups before expanding authored Q&A. Instruction splits: 207 training, 15 validation, 20 test. Twelve test examples are answerable and eight ask for unavailable information. Training supplements the authored examples with 64 short legacy TechQA training examples. Continued pretraining uses 173 documents: 13 new source pages, 32 legacy technical training documents and 128 TinyStories replay documents. Source terms and hashes are in data_manifest.json; raw HTML and checkpoints remain local.',
        '', 'The new QA data is synthetic and small, not independently expert-annotated. Prompts contain short authored documentation. Source-page separation reduces direct document overlap but does not establish independent topic/general-knowledge coverage. Refusal questions have shared generic forms across source groups. New authored examples fit the context without truncation.',
        '', '## Training and resource use','',
        '| Stage | Budget | Last validation loss | Peak PyTorch allocation MiB | Sampled GPU temperature C |',
        '|---|---|---:|---:|---|']
    for stage,run in runs.items():
        metrics=run['metrics'];thermal=thermals[stage]
        budget=f"{run['training_micro_batches']} microbatches / {run['optimizer_updates']} updates" if stage=='continuation' else f"{run['completed_epochs']} epochs / 156 updates"
        lines.append(f"| {stage} | {budget} | {metrics[-1]['validation_loss']:.4f} | {max(m['peak_gpu_memory_mb'] for m in metrics):.2f} | {thermal['minimum_c']:.0f}-{thermal['maximum_c']:.0f} |")
    lines += ['',
        'Continuation initialized from the earlier quality_full checkpoint and trained 131,072 next-token targets. Both SFT methods initialized from that new continuation checkpoint and used six epochs, batch one, accumulation eight, BF16, LR 3e-5 to 1e-6, and warmup eight. Full SFT trained 13,891,584 parameters; rank-eight/alpha-sixteen LoRA trained 110,592. A shared learning rate is a controlled comparison, not independently optimized LoRA tuning. Validation snapshots use a 0.01 minimum-improvement threshold: full epoch six and LoRA epoch five. LoRA epoch six improved loss by less than that threshold and did not replace its best snapshot.',
        '', 'The thermal guard polls NVIDIA temperature about every two seconds, pauses at 62 C until <=52 C, and stops at 72 C or on telemetry errors. Each training/evaluation batch is paced by 100 ms; CPU threads are limited to four and PyTorch allocation to 35% of GPU memory. Observations are sampled, not guaranteed absolute peaks. CPU temperature and other components are not measured. Paced throughput must not be treated as an unrestricted performance benchmark.',
        '', '## Held-out answer generation','',
        'Each model selects between greedy and a fixed sampling candidate using validation overlap F1 minus repeated-trigram rate. The selected setting is applied once to the full test split. Generation is capped at 48 tokens. Exact match normalizes whitespace/case only. Answer loss masks prompt targets. Lexical overlap is a proxy; generated commands are not executed.',
        '', '| Model | Test answer loss | Test perplexity | Answerable exact match | Exact refusal | Answerable F1 | Overall F1 | Repeated trigram rate |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['model']} | {row['loss']:.4f} | {row['perplexity']:.2f} | {row['answerable_exact_match_rate']:.3f} | {row['exact_refusal_rate']:.3f} | {row['answerable_overlap_f1']:.3f} | {row['mean_overlap_f1']:.3f} | {row['repeated_trigram_rate']:.3f} |")
    lines += ['',f"Validation-selected candidate: **{benchmark['validation_selected_model']}**. This selection uses only validation metrics and is not a production-readiness determination. Read per-example generations in benchmark.json before interpreting changes as useful answer correctness.",
        '', 'Manual inspection found malformed method names, incomplete words, and refusals on answerable questions. All 12 answerable test responses failed exact match. The overall F1 increase is substantially driven by near-template refusal wording: answerable-only F1 remains low. This run improves token prediction but does not meet the useful technical-answer goal. Do not promote it as a reliable assistant.', '', '## Held-out documentation language modeling','', '| Model | Validation document perplexity | Test document perplexity |','|---|---:|---:|']
    for name in ('before','continued'):
        result=benchmark['models'][name]['document_lm']
        lines.append(f"| {name} | {result['validation']['perplexity']:.2f} | {result['test']['perplexity']:.2f} |")
    lines += ['', 'Document perplexity scores full held-out source pages and is different from answer-only perplexity. Lower teacher-forced loss does not establish reliable generated technical answers.',
        '', '## Local checkpoints','',
        '- Continued base: `experiments/technical_v2_continuation/minigpt-medium_checkpoint.pt`',
        '- Full SFT best: `experiments/technical_v2_full/best_checkpoint.pt`',
        '- LoRA best training snapshot: `experiments/technical_v2_lora/best_checkpoint.pt`',
        '- Final standalone adapter: `experiments/technical_v2_lora/minigpt-medium_lora_adapter.pt`',
        '', 'The LoRA best snapshot contains wrapped adapter layers; use the evaluator loading path or merge into the shared base before serving. Existing API defaults and previously prepared Hub release artifacts are unchanged. See [goal and reproduction](../../../docs/technical_training_goal.md).']
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':main()
