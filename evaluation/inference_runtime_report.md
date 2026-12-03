# Inference runtime

The API uses one scheduler per application process. `create_app` accepts
`max_concurrent_requests` (default 4 active rows), `queue_capacity` (32 waiting
requests), `precision` (`fp32`, `fp16`, `bf16`), and `quantization` (`None`, 8, 4).
FP16/BF16 serving requires CUDA; BF16 checks device support at startup.

## Cache and batching

`model/cache.py` allocates each layer's KV tensors once per admitted cohort,
bounded by the configured context length. Prefill and decode append into this
storage without concatenating the KV prefix. Completed/cancelled rows are removed;
compacting a cohort can allocate replacement storage. There is no paged allocator.
`DecodeState` exposes explicit prefill/decode/release operations for direct callers.

The scheduler admits waiting requests between token steps. Requests with identical
prompt lengths share prefill and decode forwards. Different lengths occupy separate
cohorts, preserving absolute positional indices without padding. A single worker
serializes model execution while the event loop serves concurrent clients. Queue
overflow returns HTTP 429 with Retry-After. Streaming and ordinary responses use
the same scheduler. Each consumer has a two-event buffer; stalled consumers are
cancelled so that they cannot accumulate unlimited output or block other clients.
Disconnects are polled while waiting, and cancellation releases the row on the next
scheduler cycle. An already running device forward completes before reclamation.

## Quantization

CPU INT8 uses PyTorch dynamic quantized Linear operations. CPU INT4 uses PyTorch's
packed INT4 matrix multiplication with groups of 32 and padded input/output sizes.
Neither CPU path reconstructs the entire floating-point weight matrix per forward.
The INT4 interface is a private PyTorch API and can require adjustment on upgrades.
PyTorch currently emits a deprecation notice for the dynamic INT8 API.

CUDA quantization uses the portable packed-storage implementation and reconstructs
weights for floating-point computation. It does not provide integer CUDA kernels
or promise speedups. Quantization covers Linear modules; embeddings and a tied
output projection retain their floating-point weights. Measure quality and latency
before selecting a serving format.

## Validation

Install `requirements-dev.txt`, then run:

```powershell
.\.venv\Scripts\python.exe -m pytest evaluation/test_inference_runtime.py -q
```

Six checks passed on CPU: SDPA cached/uncached equivalence and stable cache storage;
batched scheduler output, overflow, cancellation and reuse; native INT8 forward;
packed INT4 numerical error; concurrent API responses and streaming completion;
and disconnect cleanup. These are functional checks, not a load-test or a claim
that CUDA kernels, network disconnect timing, and all device combinations have
been exhaustively tested.
