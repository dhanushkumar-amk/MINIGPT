"""Generate static README charts solely from tracked benchmark artifacts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path('evaluation/results')
    phase17 = json.loads((root/'phase17/benchmark.json').read_text(encoding='utf8'))
    architecture = json.loads((root/'modern_architecture_comparison.json').read_text(encoding='utf8'))
    out = Path('docs/assets')
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for axis, device in zip(axes, ('cpu', 'cuda')):
        rows = [r for r in phase17['inference'] if r['device']==device]
        values = [r['aggregate_tokens_per_second'] for r in rows]
        bars = axis.barh([r['variant'].replace(device+'_', '') for r in rows], values, color='#356ab0')
        axis.bar_label(bars, fmt='%.1f', padding=4)
        axis.set_xlim(0, max(values)*1.23)
        axis.set_xlabel('Output tokens / second (higher is better)')
        axis.set_title('CPU · four threads' if device=='cpu' else 'CUDA · RTX 3050')
    fig.suptitle('Direct inference · fixed prompt, 24 output tokens, 20 measured runs')
    fig.savefig(out/'inference_throughput.png', dpi=180)
    plt.close(fig)
    rows = [r for r in phase17['inference'] if r['variant'] in ('cpu_fp32','cpu_int8','cpu_int4')]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    labels = [r['variant'].replace('cpu_', '').upper() for r in rows]
    bars = axes[0].bar(labels, [r['serialized_state_bytes']/2**20 for r in rows], color='#356ab0')
    axes[0].bar_label(bars, fmt='%.2f', padding=3)
    axes[0].set_ylim(0,65)
    axes[0].set_ylabel('Serialized state size (MiB)')
    bars = axes[1].bar(labels, [r['test']['answer_token_perplexity'] for r in rows], color='#44846a')
    axes[1].bar_label(bars, fmt='%.2f', padding=3)
    axes[1].set_ylim(0,100)
    axes[1].set_ylabel('Test answer-token perplexity (lower is better)')
    fig.suptitle('CPU quantization · embeddings/output remain floating point; 61 test examples')
    fig.savefig(out/'quantization_size_quality.png', dpi=180)
    plt.close(fig)
    rows = architecture['experiments']
    fig, axis = plt.subplots(figsize=(9,4), layout='constrained')
    bars = axis.bar([r['variant'] for r in rows], [r['metrics']['validation_loss'] for r in rows], color=['#44846a' if r['variant']=='modern' else '#356ab0' for r in rows])
    axis.bar_label(bars, fmt='%.3f', padding=3)
    axis.set_ylim(0,8.4)
    axis.set_ylabel('Validation cross entropy (lower is better)')
    axis.set_title('Architecture comparison · 16,384 training tokens each, one seed')
    fig.savefig(out/'architecture_comparison.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
