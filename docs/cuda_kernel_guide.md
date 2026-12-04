# CUDA fundamentals and kernel experiments

## Execution model

A GPU launches a grid of cooperating programs. In CUDA C++, those programs are
organized into thread blocks and warps. Triton expresses blocks of tensor elements
and maps them onto the GPU execution hierarchy. In this project, one RMSNorm
program handles one row. `tl.program_id(0)` selects that row, and
`tl.arange(0, BLOCK)` identifies its feature offsets. SwiGLU instead assigns a
contiguous block of 1,024 flattened elements to each program.

Adjacent lanes load adjacent addresses for coalesced memory access. Global memory
traffic and kernel-launch overhead matter for these small operations. RMSNorm
reduces the row's squared values, computes an inverse square root and applies
the learned weight in one launch. SwiGLU combines SiLU activation and the gate/value
product, avoiding an intermediate activation tensor. Its matrix projections remain
ordinary PyTorch Linear operations; this is not a fused feed-forward GEMM.

Widths are padded to a power-of-two tile for row reductions. Masks prevent padded
lanes from reading or writing outside valid tensors, and zero fill keeps masked
lanes out of sums. Reductions accumulate in FP32 even when inputs are FP16/BF16.
Outputs use the input dtype. The fused residual RMSNorm kernel rounds the residual
sum to the input dtype before normalization to match the specified reference.

Larger tiles consume more registers/shared resources and can reduce occupancy.
The wrappers cap normalization width at 65,536 and require contiguous CUDA tensors.
These kernels are examples with fixed launch choices, not autotuned universal
replacements. No backward kernels are supplied; training retains PyTorch.

## Operations implemented

| Operation | Fused work | Use |
|---|---|---|
| RMSNorm | Row reduction, inverse RMS, affine scale | Opt-in RMSNorm module |
| SwiGLU activation | SiLU and elementwise product | Opt-in SwiGLU module |
| Residual RMSNorm | Residual sum, normalization, scale | Standalone fusion experiment |

The model integration is explicit:

```python
import torch
from inference.triton_kernels import enable_triton_inference

model.cuda().eval()
enable_triton_inference(model)
with torch.inference_mode():
    logits = model(input_ids.cuda())
```

Only RMSNorm/SwiGLU layers use the opt-in path. Baseline LayerNorm/GELU layers
retain their implementation. Calling `model.train()` or enabling autograd selects
the original PyTorch module path. Direct kernel calls reject inputs requiring
gradients when autograd is enabled. Checkpoint keys and shapes are unchanged.
Residual-plus-RMSNorm remains a separately tested primitive rather than a decoder
rewrite; fusing it into a pre-norm residual block requires preserving both streams.

## Timing and CUDA Graphs

CUDA work is asynchronous. Ordinary host elapsed time without synchronization can
measure enqueue time rather than completion. This benchmark records CUDA events
around repeated launches and waits for the end event. Each sample averages 100
calls; twenty samples follow ten warmups. Compilation and graph capture are excluded.
Eager event intervals can include gaps caused by Python launch overhead, and eager
operations allocate output tensors. These are microbenchmarks, not isolated
instruction-throughput measurements.

CUDA Graphs capture operations and tensor addresses, then replay them with lower
launch overhead and reusable storage. Inputs may change in place, but shapes and
addresses remain fixed. The experiment captures both PyTorch and Triton operations,
replays before checking outputs, modifies input values without changing addresses,
and checks replay against a fresh reference. It does not implement capture for the
dynamic request scheduler or variable-length KV state.

## Install and reproduce

The project environment used Windows, PyTorch 2.11.0+cu128, Triton 3.6.0 and an
RTX 3050 (compute capability 8.6). Optional dependencies are separate from the
baseline CPU/CI requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-kernels.txt
.\.venv\Scripts\python.exe -m pytest evaluation/test_triton_kernels.py -q
.\.venv\Scripts\python.exe -m evaluation.benchmark_cuda_kernels
```

The Windows package/version follows the [Triton Windows compatibility table](https://github.com/triton-lang/triton-windows).
Only the Windows package was exercised here; the Linux requirement is a version
match for that platform, not evidence of a Linux test run.

Inspect [benchmark results](../evaluation/results/cuda_kernels/report.md),
[raw timing samples](../evaluation/results/cuda_kernels/benchmark.json) and
[CSV timings](../evaluation/results/cuda_kernels/timings.csv). Correctness is checked
before timing for every measured case. Tests also cover width 31, model output
agreement and training fallback. Numerical tolerances vary by dtype; passing them
does not establish downstream model quality or overall token-throughput gains.

## NVIDIA profiling status

The completed follow-up used a portable Nsight Systems 2026.4.0.0 extraction to
capture CUDA/NVTX activity. The saved `kernels.nsys-rep` trace is 219,956 bytes;
its SHA256 was checked against the [capture receipt](../evaluation/results/cuda_kernels/nvidia_profile.json).
Custom-kernel statistics are saved in [CSV](../evaluation/results/cuda_kernels/nsight_kernel_stats.csv).
This satisfies the checklist's NVIDIA-tool profiling experiment. The portable
installation does not imply the system-wide installer completed.

CPU sampling/context-switch tracing was disabled without administrator privileges,
and Nsight Compute hardware counters were denied by Windows performance-counter
permissions. No occupancy/counter analysis is claimed. `nvidia-smi` telemetry and
the Phase 18 PyTorch CUDA profiler are separate evidence sources.

To capture another workload with an available NVIDIA profiler:

```powershell
python -m evaluation.profile_nvidia --tool nsys --executable 'C:/path/to/nsys.exe'
python -m evaluation.profile_nvidia --tool ncu --executable 'C:/path/to/ncu.exe'
```

The runner inserts NVTX ranges around custom-kernel workloads and stores large
traces under ignored experiments/. A tracked status file records success, failure
or missing tooling. Nsight permissions/driver support depend on the host; a
failed command is not converted into a successful profiling claim.

Primary references: [Triton normalization tutorial](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html),
[PyTorch CUDA Graphs notes](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs),
[Nsight Systems guide](https://docs.nvidia.com/nsight-systems/UserGuide/), and
[Nsight Compute CLI guide](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html).
The guide supplies learning material and runnable examples; it does not certify
that a reader has completed CUDA training.
