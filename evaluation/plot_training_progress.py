"""Plot completed Wikipedia stages from saved measurements, with source hashes."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path('evaluation/results')
    out = root/'training_progress'
    rows = []
    sources = []
    for stage, total in [('1m', 1), ('5m', 6), ('11m', 11), ('21m', 21), ('31m', 31)]:
        path = root/f'wikitext_{stage}'/'summary.json'
        record = json.loads(path.read_text(encoding='utf8'))
        declared = record.get('cumulative_wikipedia_training_targets', total*1_000_000)
        if declared != total*1_000_000:
            raise ValueError(f'Unexpected lineage in {path}')
        rows.append(dict(cumulative_millions=total,
            stage_targets=record['training_target_tokens'],
            validation_perplexity=record['after']['validation']['perplexity'],
            test_perplexity=record['after']['test']['perplexity'],
            training_targets_per_second=record['training_tokens_per_second'],
            known_prompt_exact_rate=record['after']['trained_qa_checks']['exact_match_rate']))
        sources.append(dict(path=path.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    out.mkdir(parents=True, exist_ok=True)
    with plt.style.context('seaborn-v0_8-whitegrid'):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        x = [r['cumulative_millions'] for r in rows]
        axes[0].plot(x, [r['validation_perplexity'] for r in rows], marker='o', label='Validation')
        axes[0].plot(x, [r['test_perplexity'] for r in rows], marker='s', label='Test (repeated diagnostic)')
        axes[0].set(title='Wikipedia text modeling', xlabel='Cumulative Wikipedia targets (millions)', ylabel='Perplexity (lower is better)')
        axes[0].legend(fontsize=8)
        axes[1].bar([str(n) for n in x], [r['training_targets_per_second'] for r in rows], color='#5375b9')
        axes[1].annotate('Includes recorded\nWindows sleep',
                         (len(rows)-1, rows[-1]['training_targets_per_second']),
                         xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8)
        axes[1].set(title='Elapsed-time training throughput', xlabel='Cumulative Wikipedia targets (millions)', ylabel='Supervised targets per second')
        fig.suptitle('Same 13.9M model, 8,192-token vocabulary and fixed 32,768-target evaluation streams', fontsize=10)
        figure = out/'wikipedia_progress.png'
        fig.savefig(figure, dpi=180)
        plt.close(fig)
    evidence = dict(rows=rows, sources=sources,
        figure_sha256=hashlib.sha256(figure.read_bytes()).hexdigest(),
        scope='Raw Wikipedia branches only. No QA/replay targets included. Throughput includes pacing, checkpoint saves and any interruption inside the training loop; excludes preparation and evaluation. The 31M stage includes an application-requested Windows sleep; see its environment_events.json. Repeated validation/test streams are not new untouched tests. Lower perplexity is not factual QA accuracy.')
    (out/'measurements.json').write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf8')
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
