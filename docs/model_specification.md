# Complete model specification

This specification describes the **published technical-v3 medium baseline**. Values are verified against the [model configuration](../configs/medium.yaml), [implementation](../model/transformer.py) and [saved training run](../evaluation/results/technical_v3/training_run.json). Modern architecture options are listed separately below.

## Dimensions and parameters

| Property | Published model |
|---|---|
| Model family | Custom PyTorch decoder-only, autoregressive GPT |
| Parameters | **13,891,584 unique learned scalar parameters** |
| Parameter tensors | 76; all parameters trainable during v3 full SFT |
| Decoder blocks | 6 |
| Hidden/embedding width | 384 |
| Attention query heads | 6 |
| Key/value heads | 6; ordinary multi-head attention |
| Head dimension | 64 = 384 / 6 |
| Feed-forward intermediate width | 1,536; expansion factor 4 |
| Vocabulary | 8,192 custom byte-level BPE tokens |
| Maximum context | 256 tokens, including retained prompt and generated tokens |
| Position encoding | Learned absolute embeddings, positions 0-255 |
| Normalization | Pre-LayerNorm; final LayerNorm; epsilon 1e-5 |
| MLP activation | PyTorch GELU, default exact formulation |
| Attention activation | Softmax over permitted key positions |
| Dropout | 0.1 during training; disabled by `model.eval()` |
| Linear biases | Enabled for attention and MLP projections |
| Output projection | Tied to token embedding weights; no separate head parameters or output bias |
| Default attention backend | Manual scaled dot-product attention; SDPA is configurable |
| Published weight format | FP32, inference-only `model.safetensors`, custom MiniGPT loader |

Six blocks do not mean six individual linear layers: each block contains attention projections, a two-linear-layer MLP, two normalization layers and two residual additions.

## Exact parameter budget

Counts include learned biases and normalization scales/offsets. Shared output weights are counted once.

| Component | Parameters |
|---|---:|
| Token embeddings | 3,145,728 |
| Learned position embeddings | 98,304 |
| Attention across six blocks | 3,548,160 |
| Feed-forward networks across six blocks | 7,089,408 |
| Two LayerNorms per block, across six blocks | 9,216 |
| Final LayerNorm | 768 |
| Additional output-head parameters | 0 |
| **Total** | **13,891,584** |

Each block contains **1,774,464** parameters. Raw FP32 parameter storage is **55,566,336 bytes (52.99 MiB)**. FP16/BF16 would require 26.50 MiB for the same parameter elements. These are calculated weight-only sizes, excluding serialization metadata, activations, gradients, optimizer state, caches and runtime overhead. Actual saved file size and peak memory are separate measurements.

## Weight shapes

PyTorch linear weights use `[output_features, input_features]`. Each of the six blocks has the same shapes but its own independently learned parameters.

| Tensor | Shape | Parameters |
|---|---|---:|
| Token embedding / shared vocabulary projection | `[8192, 384]` | 3,145,728 |
| Position embedding | `[256, 384]` | 98,304 |
| Attention pre-norm scale and bias, each | `[384]` | 384 each |
| Combined Q/K/V projection weight | `[1152, 384]` | 442,368 |
| Combined Q/K/V bias | `[1152]` | 1,152 |
| Attention output weight | `[384, 384]` | 147,456 |
| Attention output bias | `[384]` | 384 |
| MLP pre-norm scale and bias, each | `[384]` | 384 each |
| MLP expansion weight | `[1536, 384]` | 589,824 |
| MLP expansion bias | `[1536]` | 1,536 |
| MLP contraction weight | `[384, 1536]` | 589,824 |
| MLP contraction bias | `[384]` | 384 |
| Final LayerNorm scale and bias, each | `[384]` | 384 each |

The causal mask is not a learned parameter. The output projection reads the token embedding matrix directly, so it does not duplicate that matrix in the parameter budget.

## How the Transformer block works

For batch size `B` and sequence length `T`, input IDs are `[B, T]`, hidden states are `[B, T, 384]`, and output logits are `[B, T, 8192]`.

```mermaid
flowchart TD
    I[Token IDs] --> E[Token embedding + learned position embedding]
    E --> D[Embedding dropout 0.1]
    D --> X[Block input x]
    X --> N1[LayerNorm]
    N1 --> A[Causal multi-head attention: 6 heads x 64]
    A --> P[Output projection + dropout 0.1]
    X --> R1[Residual addition]
    P --> R1
    R1 --> N2[LayerNorm]
    N2 --> F1[Linear: 384 to 1536]
    F1 --> G[GELU]
    G --> F2[Linear: 1536 to 384 + dropout 0.1]
    R1 --> R2[Residual addition]
    F2 --> R2
    R2 --> S[Repeat for six blocks total]
    S --> N3[Final LayerNorm]
    N3 --> H[Tied vocabulary projection]
    H --> O[Next-token logits]
```

For one block, the residual computation is:

```text
u = x + Dropout(AttentionOutput(CausalAttention(LayerNorm1(x))))
y = u + Dropout(LinearDown(GELU(LinearUp(LayerNorm2(u)))))
```

Attention additionally drops attention probabilities during training. There is no extra dropout between GELU and the second MLP linear layer in this implementation.

## Algorithms and activations

**Causal attention:** normalize the block input, project it into Q, K and V, then reshape each to `[B, 6, T, 64]`. Each head computes `softmax(Q @ K.transpose(-2, -1) / sqrt(64) + causal_mask) @ V`. Future positions are masked. Concatenate the heads, project to width 384 and add the residual. In the manual implementation masked scores use the dtype's minimum finite value. SDPA applies the same permitted-position mask through PyTorch's attention API.

**LayerNorm:** normalize each token across its 384 channels, then apply learned scale and offset: `(x - mean(x)) / sqrt(var(x) + 1e-5) * gamma + beta`.

**GELU:** `GELU(x) = x * Phi(x)`, where `Phi` is the standard normal cumulative distribution function. This is the baseline MLP's nonlinear activation. The final vocabulary projection returns logits; training cross-entropy applies the required log-softmax internally.

**Training objective:** next-token cross-entropy. General pretraining learns shifted token targets; technical SFT masks prompt labels so loss is applied to answer targets. Perplexity is the exponential of the relevant mean cross-entropy.

**Generation:** autoregressively append one token at a time. The generation implementation supports temperature, top-k, top-p and repetition penalties. These are decoding settings rather than learned model weights. A KV cache stores previous attention keys and values to avoid recomputing their projections during decoding; it does not expand the learned 256-token context.

For batch one at 256 cached tokens, the baseline's logical K/V tensors contain `2 * 6 layers * 6 heads * 256 * 64 = 1,179,648` elements: **4.50 MiB in FP32 or 2.25 MiB in FP16/BF16**, excluding allocator overhead and additional batching buffers.

## Dropout and initialization

Dropout probability **0.1** is applied to summed input embeddings, attention probabilities, attention output projections and MLP outputs. In training, retained values are scaled by `1 / (1 - 0.1)`. In evaluation dropout is disabled, including SDPA's attention dropout.

Embeddings and linear weights start from a normal distribution with mean zero and standard deviation **0.02**; linear biases start at zero. Attention output and MLP contraction weights use depth-scaled standard deviation `0.02 / sqrt(2 * 6)`, approximately **0.0057735**. LayerNorm scales start at one and offsets at zero. These describe initialization before training; the released weights contain learned values after the training lineage.

## Latest v3 training settings

Source: [saved run](../evaluation/results/technical_v3/training_run.json) and [SFT configuration](../configs/technical_v3_sft.yaml). These describe the latest adaptation, not the entire original pretraining budget.

| Setting | Value |
|---|---|
| Starting weights | Best technical-v2 full-SFT checkpoint |
| Adaptation | Full SFT; all 13,891,584 parameters trainable |
| Optimizer | AdamW; betas `(0.9, 0.95)`, epsilon `1e-8` |
| Weight decay | 0.01 for matrix-like parameters; zero for one-dimensional biases/norm parameters |
| Learning rate | Peak `1e-4`, minimum `1e-6` |
| Schedule | 16 optimizer-step linear warmup, followed by cosine decay |
| Batch and accumulation | Microbatch 1; accumulation 4; nominal effective batch 4 examples |
| Gradient clipping | Maximum gradient norm 1.0 |
| Compute precision | CUDA BF16 mixed precision; released parameters stored in FP32 |
| Seed | 73 |
| Training / validation examples | 754 augmented training records / 15 validation records |
| Per-epoch cap | 256 microbatches; these bounded epochs need not traverse the entire dataset |
| Early stopping | Maximum 8 epochs; patience 3, minimum improvement 0.01; stopped after 5 |
| Published selection | Best validation checkpoint, epoch 2 |
| Resource controls | Four CPU threads, GPU memory fraction 0.35, 100-ms batch pacing |
| GPU thermal guard | Pause 62 C; resume 52 C; stop 72 C or telemetry failure |

AdamW and scheduler details are in [optimization.py](../training/optimization.py). Temperature readings are sampled and CPU temperature is not measured. The resource controls do not guarantee a particular system temperature.

## Optional architectures and runtime choices

The repository also supports **RoPE** instead of learned positions, **RMSNorm** instead of LayerNorm, **SwiGLU** instead of the GELU MLP, and **GQA** with fewer KV heads. SwiGLU computes `SiLU(gate(x)) * value(x)` before its output projection. RMSNorm uses a learned scale and epsilon `1e-6`; RoPE rotates Q/K feature pairs with base 10,000. The [experimental configuration](../configs/experimental.yaml) and [architecture report](../evaluation/modern_architecture_report.md) describe these experiments. Changing architecture can alter tensor shapes and parameter counts, requiring compatible weights.

Runtime options include manual attention or SDPA, FP32/FP16/BF16, CPU INT8 and packed INT4 experiments. Storage precision, compute precision and activation precision are distinct. Consult the [runtime report](../evaluation/inference_runtime_report.md) for implementation and hardware constraints. Optional Triton kernels and CUDA Graph experiments are described in the [CUDA guide](cuda_kernel_guide.md).

## Weights, reproducibility and limitations

Download the research weights using the [README loading instructions](../README.md#quick-start). The [model card](technical_v3_model_card.md) documents the training lineage, package contents and limitations; the [upload receipt](../evaluation/results/technical_v3/huggingface_upload.json) records the published revision. The package uses custom MiniGPT loaders, not Transformers AutoModel, and excludes optimizer/RNG state needed for exact training resumption.

This model is an educational research checkpoint. The fresh v3 test recorded **0/16 exact matches on answerable technical prompts**. Lower perplexity did not establish reliable answer generation. The useful source-backed demo comes from a separate **91-fact catalog**, not these neural weights.

To inspect the parameter count locally without loading trained weights:

```powershell
.\.venv\Scripts\python.exe -c "from model import GPTConfig, GPTModel; c=GPTConfig.from_yaml('configs/medium.yaml'); m=GPTModel(c); print(c.parameter_breakdown()); print(m.count_parameters())"
```

This initializes an untrained CPU model and prints the architecture's parameter budget; it does not train, benchmark or download anything.
