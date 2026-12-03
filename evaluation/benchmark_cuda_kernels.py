"""Correctness-gated CUDA-event microbenchmarks and static CUDA Graph experiments."""
import argparse
import csv
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


def measure(operation, repeats, iterations):
    samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            operation()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end)*1000/iterations)
    return {'median_microseconds':float(np.median(samples)), 'p95_microseconds':float(np.percentile(samples,95)), 'samples_microseconds':samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default='evaluation/results/cuda_kernels')
    parser.add_argument('--repeats',type=int,default=20)
    parser.add_argument('--iterations',type=int,default=100)
    parser.add_argument('--profile-only',action='store_true')
    args = parser.parse_args()
    if args.repeats < 2 or args.iterations < 1:
        parser.error('repeats >= 2 and iterations >= 1 required')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    import triton
    from inference.triton_kernels import rmsnorm, swiglu, residual_rmsnorm
    torch.manual_seed(42)
    rows = []
    started = time.perf_counter()
    with torch.inference_mode():
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for shape in ((1,384),(128,384),(512,1536)):
                x = torch.randn(shape,device='cuda',dtype=dtype)
                value = torch.randn_like(x)
                weight = torch.randn(shape[-1],device='cuda',dtype=dtype)
                def norm(a):
                    return (a.float()*torch.rsqrt(a.float().square().mean(-1,keepdim=True)+1e-6)*weight.float()).to(dtype)
                operations = {
                    'rmsnorm':(lambda: norm(x),lambda: rmsnorm(x,weight)),
                    'swiglu':(lambda: (torch.nn.functional.silu(x.float())*value.float()).to(dtype),lambda: swiglu(x,value)),
                    'residual_rmsnorm':(lambda: (x+value,norm(x+value)),lambda: residual_rmsnorm(x,value,weight)),
                }
                for name,(reference,kernel) in operations.items():
                    expected, actual = reference(),kernel()
                    tolerance = 2e-5 if dtype==torch.float32 else .04 if dtype==torch.bfloat16 else .005
                    torch.testing.assert_close(actual,expected,atol=tolerance,rtol=tolerance)
                    for _ in range(10):
                        reference();kernel()
                    torch.cuda.synchronize()
                    if args.profile_only:
                        with torch.cuda.nvtx.range(f'{name}_{dtype}_{shape}'):
                            for _ in range(10): kernel()
                        continue
                    timings = {}
                    for backend,operation in [('torch_eager',reference),('triton_eager',kernel)]:
                        timings[backend] = measure(operation,args.repeats,args.iterations)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            captured = operation()
                        graph.replay()
                        torch.cuda.synchronize()
                        replayed = captured
                        torch.testing.assert_close(replayed,expected,atol=tolerance,rtol=tolerance)
                        # Validate replay after changing input contents at fixed addresses.
                        original = x.clone()
                        x.add_(.01)
                        graph.replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(captured,reference(),atol=tolerance,rtol=tolerance)
                        x.copy_(original)
                        graph.replay()
                        torch.cuda.synchronize()
                        timings[backend.replace('eager','graph')] = measure(graph.replay,args.repeats,args.iterations)
                        del captured, graph, replayed
                    rows.append(dict(operation=name,shape=list(shape),dtype=str(dtype),
                        correctness=True,timings=timings,
                        eager_speedup=timings['torch_eager']['median_microseconds']/timings['triton_eager']['median_microseconds']))
                    print(f'{name} {dtype} {shape}: {rows[-1]["eager_speedup"]:.2f}x',flush=True)
    if args.profile_only:
        torch.cuda.synchronize()
        return
    out = Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    nvidia = subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],capture_output=True,text=True)
    report = dict(seed=42,gpu=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability()),
        torch_version=torch.__version__,triton_version=triton.__version__,cuda_version=torch.version.cuda,
        platform=platform.platform(),nvidia_smi=nvidia.stdout.strip(),
        nsight_systems=shutil.which('nsys'),nsight_compute=shutil.which('ncu'),
        eager_warmup_calls_per_backend=10,graph_warmup_replays_per_backend=3,repeats=args.repeats,iterations_per_sample=args.iterations,
        elapsed_seconds=time.perf_counter()-started,results=rows,
        methodology='CUDA events on current stream, repeated launches averaged within each sample; allocation included in eager calls, graph captures reuse static storage. Compilation/capture/warmup excluded. FP32 accumulation references for norm and fused SwiGLU. Graph replays validated with changed inputs at fixed addresses. Microbenchmarks exclude GEMMs and end-to-end model execution; no general throughput claim.')
    (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    flat=[]
    for row in rows:
        for backend,timing in row['timings'].items():
            flat.append(dict(operation=row['operation'],shape='x'.join(map(str,row['shape'])),dtype=row['dtype'],backend=backend,
                median_microseconds=timing['median_microseconds'],p95_microseconds=timing['p95_microseconds']))
    with (out/'timings.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# Custom CUDA kernel results','',report['methodology'],'',f"GPU: {report['gpu']}; PyTorch {report['torch_version']}; Triton {report['triton_version']}.",'',
        '| Operation | Shape | Dtype | PyTorch eager us | Triton eager us | Eager ratio | PyTorch graph us | Triton graph us |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        times=row['timings']
        lines.append(f"| {row['operation']} | {row['shape']} | {row['dtype']} | {times['torch_eager']['median_microseconds']:.2f} | {times['triton_eager']['median_microseconds']:.2f} | {row['eager_speedup']:.2f}x | {times['torch_graph']['median_microseconds']:.2f} | {times['triton_graph']['median_microseconds']:.2f} |")
    lines += ['','A ratio below 1 means the Triton eager path was slower. Graphs use fixed shapes/addresses; this experiment does not implement dynamic scheduler capture. Kernels are inference-only; training retains PyTorch autograd. Nsight availability is recorded separately from these CUDA-event timings.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
