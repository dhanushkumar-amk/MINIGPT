# System architecture

## Data and training

```mermaid
flowchart TD
    TS[TinyStories raw documents] --> Clean[Normalize and deduplicate]
    Clean --> Split[Seeded train/validation/test splits]
    Split --> BPE[Custom byte-level BPE tokenizer: 8192 tokens]
    BPE --> Tokens[Binary next-token streams]
    Tokens --> Pretrain[GPT pretraining: AdamW, warmup/cosine, accumulation]
    TQ[TechQA raw questions, answers and contexts] --> QA[Answerable records: 481 train / 60 validation / 61 test]
    QA --> Docs[Reserve validation/test documents; deduplicate passages]
    Docs --> Continue[Technical continuation plus TinyStories replay]
    Pretrain --> Continue
    Continue --> Full[Full SFT: answer-only loss]
    Continue --> LoRA[LoRA: frozen base, rank-8 QKV/output adapters]
    QA --> Full
    QA --> LoRA
    Full --> Eval[Validation setting selection and held-out test evaluation]
    LoRA --> Eval
    Eval --> Reports[JSON/CSV results, charts and model card]
```

QA training receives only the training records; the diagram's shared QA node
represents the split collection, not permission to train on validation/test rows.
Technical continuation reserves documentation associated with held-out questions.
Some benchmarks use QA prompts that include a truncated documentation excerpt.

## Decoder block

```mermaid
flowchart LR
    IDs[Token IDs] --> Emb[Token embedding]
    Emb --> Pos[Learned positions or RoPE inside attention]
    Pos --> Norm1[LayerNorm or RMSNorm]
    Norm1 --> QKV[QKV projections: MHA or GQA]
    QKV --> Cache[Request/cohort KV cache]
    Cache --> Attn[Manual causal attention or PyTorch SDPA]
    Attn --> Add1[Residual addition]
    Pos --> Add1
    Add1 --> Norm2[LayerNorm or RMSNorm]
    Norm2 --> FF[GELU MLP or SwiGLU]
    FF --> Add2[Residual addition]
    Add1 --> Add2
    Add2 --> Repeat[Repeat decoder blocks]
    Repeat --> Final[Final normalization and tied vocabulary projection]
```

Baseline medium: 6 blocks, width 384, 6 query heads, 256-token context and
13,891,584 parameters. Modern debug experiments use 2 blocks, width 128, 4 query
heads and 2 KV heads. GQA preserves compact KV storage and expands heads transiently
for the portable attention operation. Architecture changes that alter tensor
shapes require corresponding checkpoints.

## Serving and backpressure

```mermaid
flowchart TD
    Client[React playground or HTTP client] --> Gate[Bearer auth, per-key rate limit, body bound]
    Gate --> Validate[Pydantic schemas, model and token limits]
    Validate --> Legacy[Native generation/chat routes]
    Validate --> Compat[Text-only /v1 completion routes]
    Legacy --> Retrieval[Optional lexical TechQA lookup]
    Retrieval --> Hit[Return source answer when matched]
    Retrieval --> Queue[Bounded waiting queue]
    Compat --> Queue
    Queue --> Cohorts[Admit requests between steps; group equal prompt lengths]
    Cohorts --> Prefill[Prefill into preallocated per-layer KV tensors]
    Prefill --> Decode[Decode one token per active row]
    Decode --> Sample[Greedy or temperature/top-k/top-p/penalty]
    Sample --> Stream[SSE or accumulated response]
    Sample --> Decode
    Stream --> Cancel[Disconnect, EOS, length or context completion]
    Cancel --> Release[Remove rows and release cache]
    Gate --> Metrics[Prometheus /metrics]
    Decode --> Metrics
```

One scheduler owns model execution per API process. Worker threads run model
forwards off the event loop. Waiting requests and per-consumer event buffers are
bounded; slow consumers are cancelled. Cohort compaction can allocate replacement
cache tensors. There is no distributed scheduler or paged KV allocator.

## Deployment and observability

```mermaid
flowchart LR
    Commit[GitHub push or pull request] --> Tests[CPU tests and JUnit artifact]
    Tests --> Build[Docker build]
    Build --> Main[On main: GHCR SHA/latest image delivery]
    Main --> Operator[Operator starts container with read-only model mount]
    Operator --> API[Single-worker FastAPI/Uvicorn]
    API --> Health[Liveness/readiness probes]
    API --> Scrape[Prometheus-format metrics endpoint]
```

Prometheus/Grafana servers are not deployed by this repository. CI delivers an
image, not an automatic deployment. The Docker image uses CPU PyTorch; local
benchmarks also exercised CUDA on an RTX 3050. Checkpoints are mounted separately.
