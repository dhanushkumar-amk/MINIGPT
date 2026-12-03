"""Reproducible Phase 17 measurements with explicit backend and metric scopes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from torch.nn import functional as F

from api.server import create_app
from evaluation.evaluate_generation import _words, _repeated_ngram_rate, _overlap_precision
from inference.generation import generate_text
from inference.runtime import configure_inference
from model import GPTConfig, GPTModel
from model.cache import allocate_cache
from tokenizer.bpe import BytePairTokenizer


def synchronize(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)


def percentiles(values):
    return {f'p{p}': float(np.percentile(values, p)) for p in (50, 95, 99)}


def write_summary(report, out):
    quality_rows = []
    for row in report['inference']:
        for split in ('validation', 'test'):
            if split in row:
                quality_rows.append(dict(variant=row['variant'], split=split,
                    **{key: value for key, value in row[split].items() if key != 'examples'}))
    tables = {'quality': quality_rows,
              'training': [report['training']],
              'concurrency': [dict(clients=row['clients'], requests=row['requests'],
                  requests_per_second=row['requests_per_second'], output_tokens_per_second=row['output_tokens_per_second'],
                  **row['request_latency_seconds']) for row in report['concurrency']]}
    for name, rows in tables.items():
        if rows:
            with (out/f'{name}.csv').open('w', newline='', encoding='utf8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    lines = ['# Phase 17 benchmark', '', report['methodology'], '',
        f"Hardware: {report['gpu']}; CPU: {report['cpu']}; PyTorch {report['torch_version']}. Seed 42; four CPU threads.",
        '', '## Direct inference', '',
        '| Variant | TTFT P50 ms | TPOT P50 ms | Latency P50/P95/P99 ms | Tokens/s | State MiB | Peak GPU MiB |',
        '|---|---:|---:|---|---:|---:|---:|']
    for r in report['inference']:
        latency = '/'.join(f"{r['latency_seconds'][f'p{p}']*1000:.2f}" for p in (50,95,99))
        memory = f"{r['peak_gpu_allocated_bytes']/2**20:.2f}" if r['peak_gpu_allocated_bytes'] is not None else 'n/a'
        lines.append(f"| {r['variant']} | {r['ttft_seconds']['p50']*1000:.2f} | {r['tpot_seconds']['p50']*1000:.2f} | {latency} | {r['aggregate_tokens_per_second']:.1f} | {r['serialized_state_bytes']/2**20:.2f} | {memory} |")
    lines += ['', '## Full TechQA quality splits', '',
        'Answer-token loss masks the prompt, scores only the reference answer portion that fits the context, and appends EOS when it fits. This is conditional answer perplexity, not full-document perplexity. Generation uses greedy decoding, EOS stopping and a 32-token limit. Exact match is the reported technical answer accuracy measure; it is strict and does not replace semantic review. Repetition uses word trigrams and can miss character loops.', '',
        '| Variant | Split | Loss | Perplexity | Exact match | Answer overlap | Repeated trigrams |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in report['inference']:
        for split in ('validation', 'test'):
            if split in r:
                q = r[split]
                lines.append(f"| {r['variant']} | {split} | {q['answer_token_loss']:.4f} | {q['answer_token_perplexity']:.2f} | {q['exact_match_rate']:.4f} | {q['mean_answer_overlap_precision']:.4f} | {q['mean_repeated_trigram_rate']:.4f} |")
    t = report['training']
    lines += ['', '## Training', '', f"{t['tokens_per_second']:.1f} tokens/s over {t['tokens']} tokens and {t['measured_updates']} updates on {t['device']}. {t['note']}", '',
        '## Concurrent API requests', '', '| Clients | Requests/s | Output tokens/s | Request P50/P95/P99 ms |', '|---:|---:|---:|---|']
    for r in report['concurrency']:
        latency = '/'.join(f"{r['request_latency_seconds'][f'p{p}']*1000:.2f}" for p in (50,95,99))
        lines.append(f"| {r['clients']} | {r['requests_per_second']:.2f} | {r['output_tokens_per_second']:.1f} | {latency} |")
    lines += ['', '## Scope and reproduction', '',
        'CPU INT8/INT4 use native packed kernels. Embeddings and tied output weights remain floating point. State size is serialized state_dict size, excluding optimizer, interpreter and runtime workspace. GPU peak includes live tensors during direct decoding; CPU peak allocator memory is not measured. The fixed inference prompt and short outputs are a microbenchmark, not representative production traffic. P99 has high uncertainty with only 20 runs. Concurrent tests are in-process ASGI tests, not network load tests. No inference precision or quantization format is selected using the test split.', '',
        'Install requirements-dev.txt and run:', '', '```powershell',
        '.\\.venv\\Scripts\\python.exe -m evaluation.benchmark_suite', '```', '',
        'Requires the local full-SFT checkpoint, tokenizer, and TechQA splits. benchmark.json records checkpoint/tokenizer/data hashes, model config, hardware, every timing sample, per-example quality outputs and concurrent-request samples. inference.csv contains the direct inference summary.']
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


@torch.inference_mode()
def timed_decode(model, ids, tokens, cached):
    cache = allocate_cache(model) if cached else None
    timestamps = []
    synchronize(ids.device)
    started = time.perf_counter()
    generated = ids
    for step in range(tokens):
        if cached:
            logits, cache = model(generated if step == 0 else generated[:, -1:],
                                  past_key_values=cache, use_cache=True)
        else:
            logits = model(generated)
        generated = torch.cat((generated, logits[:, -1].argmax(-1, keepdim=True)), 1)
        synchronize(ids.device)
        timestamps.append(time.perf_counter() - started)
    elapsed = timestamps[-1]
    return dict(ttft_seconds=timestamps[0], tpot_seconds=(elapsed-timestamps[0])/(tokens-1),
                latency_seconds=elapsed, tokens_per_second=tokens/elapsed,
                output_ids=generated[0, ids.shape[1]:].tolist())


@torch.inference_mode()
def quality(model, tokenizer, records):
    loss_sum = 0.
    count = 0
    examples = []
    device = next(model.parameters()).device
    for record in records:
        # Score answer tokens only, matching the SFT objective and tokenizer.
        prompt = tokenizer.encode(record['prompt'])
        answer = tokenizer.encode(record['response']) + [tokenizer.special_to_id['<eos>']]
        combined = (prompt + answer)[:model.config.context_length + 1]
        inputs = torch.tensor([combined[:-1]], device=device)
        targets = torch.tensor([combined[1:]], device=device)
        targets[:, :max(0, len(prompt)-1)] = -100
        logits = model(inputs)
        n = int(targets.ne(-100).sum())
        loss_sum += float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                          targets.flatten(), ignore_index=-100, reduction='sum'))
        count += n
        generated = generate_text(model, tokenizer, record['prompt'], max_new_tokens=32,
                                  temperature=0., repetition_penalty=1.)
        words = _words(generated)
        examples.append(dict(id=record['id'], generated=generated,
            exact_match=generated.strip() == record['response'].strip(),
            repeated_trigram_rate=_repeated_ngram_rate(words),
            answer_overlap_precision=_overlap_precision(words, _words(record['response']))))
    return dict(answer_tokens=count, answer_token_loss=loss_sum/count,
        answer_token_perplexity=math.exp(loss_sum/count), examples=examples,
        exact_match_rate=sum(x['exact_match'] for x in examples)/len(examples),
        mean_repeated_trigram_rate=sum(x['repeated_trigram_rate'] for x in examples)/len(examples),
        mean_answer_overlap_precision=sum(x['answer_overlap_precision'] for x in examples)/len(examples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='experiments/quality_full/minigpt-medium_sft_checkpoint.pt')
    parser.add_argument('--config', default='configs/medium.yaml')
    parser.add_argument('--tokenizer', default='tokenizer/tokenizer.json')
    parser.add_argument('--output-dir', default='evaluation/results/phase17')
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--tokens', type=int, default=24)
    args = parser.parse_args()
    if args.repeats < 2 or args.tokens < 2:
        parser.error('repeats and tokens must be at least two')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    config = GPTConfig.from_yaml(args.config)
    tokenizer = BytePairTokenizer.load(args.tokenizer)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)['model_state_dict']
    def load(device, precision='fp32', quantization=None, backend='manual'):
        model = GPTModel(config)
        model.load_state_dict(state)
        model.to(device).eval()
        for block in model.blocks:
            block.attention.sublayer.attention_backend = backend
        return configure_inference(model, precision, quantization)
    val = [json.loads(line) for line in Path('data/processed/techqa/validation.jsonl').read_text(encoding='utf8').splitlines() if line]
    test = [json.loads(line) for line in Path('data/processed/techqa/test.jsonl').read_text(encoding='utf8').splitlines() if line]
    prompt = 'Explain how to troubleshoot a database connection error.'
    rows = []
    variants = [('cpu_fp32', 'cpu', 'fp32', None, 'manual', True),
                ('cpu_int8', 'cpu', 'fp32', 8, 'manual', True),
                ('cpu_int4', 'cpu', 'fp32', 4, 'manual', True)]
    if torch.cuda.is_available():
        variants += [('cuda_fp32_cached', 'cuda', 'fp32', None, 'manual', True),
                     ('cuda_fp32_uncached', 'cuda', 'fp32', None, 'manual', False),
                     ('cuda_fp32_sdpa', 'cuda', 'fp32', None, 'sdpa', True),
                     ('cuda_fp16', 'cuda', 'fp16', None, 'manual', True)]
    for name, device, precision, quantization, backend, cached in variants:
        print(f'Benchmarking {name}', flush=True)
        model = load(device, precision, quantization, backend)
        ids = torch.tensor([tokenizer.encode(prompt)], device=device)
        if ids.shape[1] + args.tokens > config.context_length:
            raise ValueError('benchmark prompt plus output exceeds context')
        for _ in range(2):
            timed_decode(model, ids, args.tokens, cached)
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        samples = [timed_decode(model, ids, args.tokens, cached) for _ in range(args.repeats)]
        peak = torch.cuda.max_memory_allocated() if device == 'cuda' else None
        serialized = io.BytesIO()
        torch.save(model.state_dict(), serialized)
        row = dict(variant=name, device=device, precision=precision, quantization=quantization,
            attention=backend, kv_cache=cached, serialized_state_bytes=serialized.tell(),
            peak_gpu_allocated_bytes=peak, measured_runs=args.repeats, warmup_runs=2,
            output_tokens_per_run=args.tokens,
            latency_seconds=percentiles([s['latency_seconds'] for s in samples]),
            ttft_seconds=percentiles([s['ttft_seconds'] for s in samples]),
            tpot_seconds=percentiles([s['tpot_seconds'] for s in samples]),
            aggregate_tokens_per_second=args.tokens*args.repeats/sum(s['latency_seconds'] for s in samples),
            samples=samples)
        # Evaluate identical full validation/test splits for each weight format.
        if name in ('cpu_fp32', 'cpu_int8', 'cpu_int4', 'cuda_fp16'):
            row['validation'] = quality(model, tokenizer, val)
            row['test'] = quality(model, tokenizer, test)
        rows.append(row)
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()

    # Training throughput is measured on a separate reload, leaving quality weights intact.
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load(device)
    train = [json.loads(line) for line in Path('data/processed/techqa/train.jsonl').read_text(encoding='utf8').splitlines() if line]
    ids = tokenizer.encode(train[0]['prompt'] + train[0]['response'])[:config.context_length+1]
    inputs = torch.tensor([ids[:-1]]*2, device=device)
    targets = torch.tensor([ids[1:]]*2, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    def update():
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        F.cross_entropy(logits.reshape(-1, config.vocab_size), targets.flatten()).backward()
        optimizer.step()
    model.train()
    update()
    synchronize(device)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for _ in range(10):
        update()
    synchronize(device)
    duration = time.perf_counter()-started
    training = dict(device=device, precision='fp32', warmup_updates=1, measured_updates=10,
        tokens=targets.numel()*10, seconds=duration, tokens_per_second=targets.numel()*10/duration,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device == 'cuda' else None,
        note='Fixed real training batch, includes forward/backward/AdamW; excludes data loading; discarded weight updates.')
    del model, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()

    concurrency = []
    app = create_app(checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer,
                     model_config_path=args.config, device_name=device,
                     max_concurrent_requests=4, queue_capacity=32)
    with TestClient(app) as client:
        body = dict(prompt=prompt, max_new_tokens=args.tokens, temperature=0.)
        client.post('/generate', json=body).raise_for_status()
        def request(_):
            started = time.perf_counter()
            response = client.post('/generate', json=body)
            response.raise_for_status()
            return dict(seconds=time.perf_counter()-started,
                        generated_tokens=response.json()['metrics']['generated_tokens'])
        for workers in (1, 2, 4):
            started = time.perf_counter()
            with ThreadPoolExecutor(workers) as pool:
                results = list(pool.map(request, range(12)))
            elapsed = time.perf_counter()-started
            concurrency.append(dict(clients=workers, requests=12, elapsed_seconds=elapsed,
                requests_per_second=12/elapsed,
                output_tokens_per_second=sum(r['generated_tokens'] for r in results)/elapsed,
                request_latency_seconds=percentiles([r['seconds'] for r in results]), samples=results))
    report = dict(seed=42, torch_version=torch.__version__, python=platform.python_version(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        cpu=platform.processor(), cpu_threads=4, checkpoint=args.checkpoint,
        checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        tokenizer_sha256=hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest(),
        validation_sha256=hashlib.sha256(Path('data/processed/techqa/validation.jsonl').read_bytes()).hexdigest(),
        test_sha256=hashlib.sha256(Path('data/processed/techqa/test.jsonl').read_bytes()).hexdigest(),
        model_config=config.to_dict(), prompt=prompt, inference=rows, training=training, concurrency=concurrency,
        methodology='Direct timing excludes tokenization/queue/transport, synchronizes CUDA after each token, greedy fixed length with EOS disabled. TPOT excludes first token. API load test uses EOS stopping and ASGI TestClient, including queueing but excluding real network. Quality is answer-token loss/perplexity and lexical proxies; exact-match accuracy is strict, not semantic grading. Quantized CPU kernels cannot be compared to CUDA precision modes as isolated precision speedups. P99 from 20 runs is a coarse empirical estimate.')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out/'benchmark.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    write_summary(report, out)
    flat = [dict(variant=r['variant'], device=r['device'], state_bytes=r['serialized_state_bytes'],
        ttft_p50=r['ttft_seconds']['p50'], tpot_p50=r['tpot_seconds']['p50'],
        latency_p50=r['latency_seconds']['p50'], latency_p95=r['latency_seconds']['p95'],
        latency_p99=r['latency_seconds']['p99'], tokens_per_second=r['aggregate_tokens_per_second'],
        peak_gpu_bytes=r['peak_gpu_allocated_bytes']) for r in rows]
    with (out/'inference.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    print(json.dumps(flat, indent=2))


if __name__ == '__main__':
    main()
