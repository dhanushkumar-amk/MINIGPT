"""Bounded HTTP load test against an explicitly selected running MiniGPT server."""
import argparse
import asyncio
import json
import os
import time
from collections import Counter
from pathlib import Path

import httpx
import numpy as np


async def run(url, requests, concurrency, key, tokens):
    semaphore = asyncio.Semaphore(concurrency)
    headers = {'Authorization': f'Bearer {key}'} if key else {}
    samples = []
    async with httpx.AsyncClient(base_url=url, headers=headers, timeout=60.) as client:
        async def request(index):
            async with semaphore:
                started = time.perf_counter()
                status = 0
                generated = 0
                try:
                    response = await client.post('/generate', json={'prompt': 'Explain database connection errors.', 'max_new_tokens': tokens, 'temperature': 0.})
                    status = response.status_code
                    if status == 200:
                        generated = response.json()['metrics']['generated_tokens']
                except httpx.HTTPError:
                    pass
                samples.append(dict(index=index, status=status, seconds=time.perf_counter()-started, generated_tokens=generated))
        started = time.perf_counter()
        await asyncio.gather(*(request(i) for i in range(requests)))
        elapsed = time.perf_counter()-started
    successful = [s for s in samples if s['status']==200]
    return dict(url=url, requests=requests, concurrency=concurrency, tokens_requested=tokens,
        elapsed_seconds=elapsed, status_counts=dict(Counter(str(s['status']) for s in samples)),
        successful_requests_per_second=len(successful)/elapsed,
        output_tokens_per_second=sum(s['generated_tokens'] for s in successful)/elapsed,
        success_latency_seconds={f'p{p}':float(np.percentile([s['seconds'] for s in successful],p)) for p in (50,95,99)} if successful else {},
        samples=sorted(samples,key=lambda s:s['index']),
        note='Real HTTP requests; latency starts after client semaphore admission. Status 0 means transport failure. Tokens stop at EOS or context limit. Includes server queue wait; no warmup is excluded.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--requests', type=int, default=24)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--tokens', type=int, default=24)
    parser.add_argument('--output', default='evaluation/results/production/load_test.json')
    args = parser.parse_args()
    if not 1 <= args.concurrency <= args.requests <= 10000 or not 1 <= args.tokens <= 512:
        parser.error('require 1 <= concurrency <= requests <= 10000 and 1 <= tokens <= 512')
    report = asyncio.run(run(args.url, args.requests, args.concurrency, os.getenv('MINIGPT_LOAD_TEST_KEY',''), args.tokens))
    output = Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='samples'},indent=2))
    if report['status_counts'].get('200',0) != args.requests:
        raise SystemExit(1)
