# Modern architecture comparison

Date: 2026-12-03. Seed 42; CUDA FP32.

All seven variants trained from scratch with 64 microbatches of 2 x 128 tokens (16,384 training tokens), 32 optimizer updates, identical tokenizer, data ordering, learning rate and schedule. The source sample contains 256 training and 32 validation documents. Training stops at the shared microbatch limit, before consuming all sampled training tokens. Validation evaluates the shared validation stream.

| Variant | Parameters | Validation loss | Tokens/s | Peak GPU MiB |
|---|---:|---:|---:|---:|
| baseline | 1,461,760 | 7.0239 | 24107 | 70.29 |
| rope | 1,445,376 | 7.1956 | 18377 | 70.07 |
| rmsnorm | 1,461,120 | 7.0302 | 19878 | 70.90 |
| swiglu | 1,593,856 | 7.0680 | 22534 | 74.31 |
| sdpa | 1,461,760 | 7.0250 | 27567 | 68.14 |
| gqa | 1,428,736 | 7.1868 | 22676 | 69.79 |
| modern | 1,444,992 | 6.9408 | 17130 | 69.54 |

The combined modern configuration uses RoPE, RMSNorm, SwiGLU, SDPA and two KV heads for four query heads. Its feed-forward width is 384 versus 512 in the baseline to keep total parameters similar. Parameter budgets are approximate; token and optimizer-update budgets are equal. GQA caches contain two KV heads; portable attention expands those heads transiently for computation.

Modern validation loss was 6.9408 versus baseline 7.0239 after this short run. This is one seed and a small training budget, so it does not establish a general architecture advantage. Throughput and memory are single-run observations without repeated timing trials. No test-set quality claim is made.

All generated training and validation token streams were checked byte-for-byte by SHA256 and match across variants. Full configuration, sample hashes, metrics and run paths are in [JSON](results/modern_architecture_comparison.json) and [CSV](results/modern_architecture_comparison.csv). Local checkpoints remain under ignored experiments/.

## Checks

`python -m pytest evaluation/test_modern_architecture.py evaluation/test_inference_runtime.py -q`: 13 passed. Modern checks cover manual/SDPA attention, 1/2/4 KV heads, static/dynamic cache equivalence, compact KV storage, backward gradients, configuration validation and exact parameter counts. Existing baseline checkpoint tensor shapes are preserved when num_kv_heads is omitted.
