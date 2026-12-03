"""Profile bounded training and cached inference with PyTorch CPU/CUDA events."""
import argparse
import json
from pathlib import Path

import torch

from model import GPTConfig, GPTModel
from inference.generation import generate_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/debug.yaml')
    parser.add_argument('--output-dir', default='experiments/profiling')
    parser.add_argument('--summary', default='evaluation/results/training_infrastructure/profile.json')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    device = args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42)
    model = GPTModel(GPTConfig.from_yaml(args.config)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    ids = torch.randint(0, model.config.vocab_size, (2, 32), device=device)
    targets = torch.roll(ids, -1, 1)
    def train():
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(ids)
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten()).backward()
        optimizer.step()
    def infer():
        model.eval()
        generate_tokens(model, ids[:1, :8], max_new_tokens=8, temperature=0., use_cache=True)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.startswith('cuda'):
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    reports = {}
    for name, operation in [('training', train), ('inference', infer)]:
        operation()
        if device.startswith('cuda'):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        with torch.profiler.profile(activities=activities, record_shapes=True,
                                    profile_memory=True) as profiler:
            for _ in range(3):
                with torch.profiler.record_function(name):
                    operation()
                profiler.step()
            if device.startswith('cuda'):
                torch.cuda.synchronize()
        trace = out/f'{name}_trace.json'
        profiler.export_chrome_trace(str(trace))
        events = sorted(profiler.key_averages(), key=lambda x: x.self_device_time_total, reverse=True)
        reports[name] = dict(measured_steps=3, warmup_steps=1, trace=str(trace),
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
            operations=[dict(name=e.key, calls=e.count, self_cpu_microseconds=e.self_cpu_time_total,
                             self_device_microseconds=e.self_device_time_total) for e in events[:25]])
    report = dict(device=device, gpu=torch.cuda.get_device_name(0) if device.startswith('cuda') else None,
        torch_version=torch.__version__, model_config=model.config.to_dict(), seed=42,
        note='Synthetic token workload, random debug weights, FP32, batch 2 x 32 training; batch 1 x 8 prompt plus 8 output inference. Profiling adds overhead; operation times are not latency benchmarks.',
        profiles=reports)
    summary = Path(args.summary)
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
