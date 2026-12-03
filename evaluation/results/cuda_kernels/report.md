# Custom CUDA kernel results

CUDA events on current stream, repeated launches averaged within each sample; allocation included in eager calls, graph captures reuse static storage. Compilation/capture/warmup excluded. FP32 accumulation references for norm and fused SwiGLU. Graph replays validated with changed inputs at fixed addresses. Microbenchmarks exclude GEMMs and end-to-end model execution; no general throughput claim.

GPU: NVIDIA GeForce RTX 3050; PyTorch 2.11.0+cu128; Triton 3.6.0.

| Operation | Shape | Dtype | PyTorch eager us | Triton eager us | Eager ratio | PyTorch graph us | Triton graph us |
|---|---|---|---:|---:|---:|---:|---:|
| rmsnorm | [1, 384] | torch.float32 | 95.90 | 45.63 | 2.10x | 11.17 | 8.26 |
| swiglu | [1, 384] | torch.float32 | 28.14 | 42.81 | 0.66x | 8.49 | 8.66 |
| residual_rmsnorm | [1, 384] | torch.float32 | 124.09 | 49.07 | 2.53x | 12.22 | 8.46 |
| rmsnorm | [128, 384] | torch.float32 | 94.83 | 45.28 | 2.09x | 12.48 | 8.67 |
| swiglu | [128, 384] | torch.float32 | 26.94 | 43.44 | 0.62x | 8.37 | 8.71 |
| residual_rmsnorm | [128, 384] | torch.float32 | 124.73 | 49.04 | 2.54x | 14.49 | 8.22 |
| rmsnorm | [512, 1536] | torch.float32 | 123.03 | 40.76 | 3.02x | 115.12 | 32.52 |
| swiglu | [512, 1536] | torch.float32 | 83.53 | 48.94 | 1.71x | 80.93 | 47.94 |
| residual_rmsnorm | [512, 1536] | torch.float32 | 221.16 | 63.86 | 3.46x | 208.38 | 62.91 |
| rmsnorm | [1, 384] | torch.float16 | 156.27 | 45.56 | 3.43x | 14.43 | 8.22 |
| swiglu | [1, 384] | torch.float16 | 75.74 | 43.00 | 1.76x | 10.74 | 8.09 |
| residual_rmsnorm | [1, 384] | torch.float16 | 188.24 | 48.39 | 3.89x | 16.35 | 8.43 |
| rmsnorm | [128, 384] | torch.float16 | 159.97 | 45.56 | 3.51x | 17.20 | 8.49 |
| swiglu | [128, 384] | torch.float16 | 75.80 | 43.50 | 1.74x | 13.84 | 8.57 |
| residual_rmsnorm | [128, 384] | torch.float16 | 183.11 | 49.25 | 3.72x | 28.61 | 8.33 |
| rmsnorm | [512, 1536] | torch.float16 | 215.25 | 40.82 | 5.27x | 192.19 | 17.01 |
| swiglu | [512, 1536] | torch.float16 | 163.82 | 39.36 | 4.16x | 156.73 | 25.10 |
| residual_rmsnorm | [512, 1536] | torch.float16 | 261.46 | 44.49 | 5.88x | 240.40 | 32.21 |
| rmsnorm | [1, 384] | torch.bfloat16 | 156.31 | 45.26 | 3.45x | 14.45 | 8.45 |
| swiglu | [1, 384] | torch.bfloat16 | 77.19 | 43.28 | 1.78x | 10.59 | 8.39 |
| residual_rmsnorm | [1, 384] | torch.bfloat16 | 186.04 | 48.55 | 3.83x | 16.50 | 8.23 |
| rmsnorm | [128, 384] | torch.bfloat16 | 160.63 | 45.42 | 3.54x | 17.38 | 8.52 |
| swiglu | [128, 384] | torch.bfloat16 | 75.75 | 44.04 | 1.72x | 12.77 | 8.64 |
| residual_rmsnorm | [128, 384] | torch.bfloat16 | 185.31 | 49.46 | 3.75x | 26.90 | 8.65 |
| rmsnorm | [512, 1536] | torch.bfloat16 | 210.39 | 41.32 | 5.09x | 193.47 | 17.40 |
| swiglu | [512, 1536] | torch.bfloat16 | 165.43 | 40.09 | 4.13x | 158.66 | 25.04 |
| residual_rmsnorm | [512, 1536] | torch.bfloat16 | 261.61 | 45.14 | 5.80x | 241.05 | 32.25 |

A ratio below 1 means the Triton eager path was slower. Graphs use fixed shapes/addresses; this experiment does not implement dynamic scheduler capture. Kernels are inference-only; training retains PyTorch autograd. Nsight availability is recorded separately from these CUDA-event timings.
