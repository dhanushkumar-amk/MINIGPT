# MiniGPT — Product Requirements Document (PRD)

## 1. Project Overview

| Field | Details |
|---|---|
| Project Name | MiniGPT |
| Version | 1.0 |
| Category | Artificial Intelligence / Deep Learning / LLM Engineering |
| Project Type | End-to-End Language Model Development |
| Architecture | Decoder-Only Transformer |
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Initial Model Size | Approximately 14 million parameters |
| Target Hardware | RTX 3050 8GB VRAM, 32GB RAM |
| Cloud GPU Budget | Optional $5 |
| Development Duration | Estimated 6–10 weeks |
| License | MIT for original project code |

---

## 2. Project Introduction

MiniGPT is an end-to-end language model engineering project that focuses on building, training, fine-tuning, evaluating and deploying a small GPT-style language model from scratch.

Instead of downloading an existing pretrained language model, MiniGPT implements the core components of a language model using PyTorch.

The project covers the complete language model lifecycle, including:

- Dataset preparation
- Custom tokenizer development
- Transformer architecture
- Language model pretraining
- Supervised fine-tuning
- Text generation
- Inference optimization
- Model evaluation
- API deployment
- Interactive model playground

The primary purpose is to understand how modern large language models work internally and demonstrate practical AI engineering skills.

---

## 3. Problem Statement

Many AI applications depend on pretrained language models and external APIs. While these approaches simplify application development, they do not provide sufficient understanding of the internal architecture, training process, mathematical operations or inference mechanisms of language models.

MiniGPT addresses this problem by implementing a complete GPT-style language model from scratch.

The system provides a configurable environment for training small language models, experimenting with different Transformer components, evaluating model performance and deploying trained models.

---

## 4. Project Objectives

### Primary Objectives

- Understand the internal architecture of GPT-style language models.
- Implement a decoder-only Transformer using PyTorch.
- Develop and train a custom BPE tokenizer.
- Pretrain a language model using publicly available text datasets.
- Implement supervised fine-tuning.
- Develop an autoregressive text generation engine.
- Implement KV caching for efficient inference.
- Evaluate model quality and performance.
- Deploy the trained model through a REST API.
- Publish reproducible training and evaluation results.

### Secondary Objectives

- Compare traditional and modern Transformer architectures.
- Experiment with different model sizes.
- Understand training memory requirements.
- Measure the impact of architectural changes.
- Build an interactive model playground.
- Establish a foundation for future CUDA optimization.

---

## 5. Project Scope

### Included in Version 1

- Dataset preprocessing
- Dataset deduplication
- Custom BPE tokenizer
- Token embeddings
- Positional embeddings
- Causal self-attention
- Multi-head attention
- Feed-forward neural networks
- Layer normalization
- Residual connections
- Transformer decoder blocks
- GPT model architecture
- Pretraining
- Supervised fine-tuning
- LoRA experimentation
- Checkpoint management
- Mixed-precision training
- Gradient accumulation
- Learning rate scheduling
- KV caching
- Text generation
- Model evaluation
- Experiment tracking
- FastAPI inference server
- Interactive frontend
- Documentation and testing

### Excluded from Version 1

- Custom CUDA C++ kernels
- Custom Triton kernels
- CUDA Graphs
- Custom FlashAttention implementation
- Low-level GPU kernel fusion
- Distributed multi-GPU training
- Tensor parallelism
- Pipeline parallelism
- Reinforcement Learning from Human Feedback
- Mixture of Experts
- Multimodal processing
- External LLM API integration
- Retrieval-Augmented Generation

These features may be introduced in future versions.

Standard PyTorch GPU execution is allowed in Version 1. Custom GPU programming is not required.

---

## 6. Reference Repository

Repository:

https://github.com/kevinpdev/gpt-from-scratch

Reference Notebook:

https://github.com/kevinpdev/gpt-from-scratch/blob/main/llm-from-scratch.ipynb

### Concepts to Learn from the Repository

- Dataset preparation
- Tokenization
- Positional encoding
- Self-attention
- Multi-head attention
- Transformer decoder architecture
- Language model pretraining
- Supervised fine-tuning
- Text generation

### Improvements Planned for MiniGPT

- Modular Python architecture
- Configurable model sizes
- Custom tokenizer training
- Reusable training engine
- Checkpoint recovery
- Experiment management
- Modern Transformer components
- KV caching
- Advanced sampling strategies
- Model benchmarking
- API deployment
- Interactive playground
- Automated testing

The reference repository is MIT-licensed. Any reused source code must retain the applicable copyright and license notices.

The full notebook implementation has not been independently verified cell by cell. Therefore, the improvement list represents MiniGPT's planned scope rather than confirmed missing features in the reference repository.

---

## 7. Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Deep Learning | PyTorch |
| Numerical Computing | NumPy |
| Dataset Management | Hugging Face Datasets |
| Tokenizer Development | Custom BPE, Hugging Face Tokenizers |
| Configuration | YAML |
| Model Serialization | Safetensors, PyTorch checkpoints |
| Experiment Tracking | TensorBoard |
| Visualization | Matplotlib |
| Backend Framework | FastAPI |
| API Validation | Pydantic |
| API Server | Uvicorn |
| Streaming | Server-Sent Events |
| Frontend | Next.js |
| Frontend Language | TypeScript |
| Styling | Tailwind CSS |
| UI Components | shadcn/ui |
| Charts | Recharts |
| Testing | Pytest |
| Code Quality | Ruff |
| Version Control | Git and GitHub |
| Model Distribution | Hugging Face Hub |
| Deployment | Docker, optional final stage |

### Technologies Not Required

- LangChain
- LangGraph
- OpenAI API
- Gemini API
- Vector databases
- Redis
- MongoDB
- PostgreSQL
- Kubernetes

MiniGPT is a language model engineering project rather than an LLM API integration project.

---

## 8. System Architecture

```mermaid
flowchart TD
    A[Raw Text Dataset] --> B[Data Preprocessing]
    B --> C[Tokenizer Training]
    C --> D[Tokenized Dataset]
    D --> E[PyTorch DataLoader]
    E --> F[MiniGPT Transformer]
    F --> G[Pretraining Engine]
    G --> H[Model Checkpoint]
    H --> I[Supervised Fine-Tuning]
    I --> J[Fine-Tuned Model]
    J --> K[Evaluation Engine]
    J --> L[Inference Engine]
    K --> M[Experiment Dashboard]
    L --> N[FastAPI Server]
    N --> O[Interactive Playground]
```

---

## 9. Model Architecture

MiniGPT uses a decoder-only Transformer architecture designed for autoregressive language modeling.

### Architecture Flow

```mermaid
flowchart TD
    A[Input Text] --> B[Tokenizer]
    B --> C[Token IDs]
    C --> D[Token Embeddings]
    D --> E[Positional Embeddings]
    E --> F[Transformer Decoder Blocks]
    F --> G[Final Layer Normalization]
    G --> H[Language Modeling Head]
    H --> I[Logits]
    I --> J[Token Sampling]
    J --> K[Next Token]
```

### Transformer Decoder Block

```mermaid
flowchart TD
    A[Input Hidden States] --> B[Layer Normalization]
    B --> C[Masked Multi-Head Attention]
    A --> D[Residual Addition]
    C --> D
    D --> E[Layer Normalization]
    E --> F[Feed Forward Network]
    D --> G[Residual Addition]
    F --> G
    G --> H[Output Hidden States]
```

Each Transformer block contains:

1. Layer normalization
2. Causal multi-head self-attention
3. Residual connection
4. Feed-forward neural network
5. Second residual connection

Multiple Transformer blocks are stacked to increase model capacity.

---

## 10. Model Configurations

MiniGPT supports multiple configurable model sizes.

| Configuration | Debug | MiniGPT-S | MiniGPT-M | MiniGPT-L |
|---|---:|---:|---:|---:|
| Layers | 2 | 4 | 6 | 8 |
| Hidden Size | 128 | 256 | 384 | 512 |
| Attention Heads | 4 | 4 | 6 | 8 |
| Vocabulary | 8,192 | 8,192 | 8,192 | 8,192 |
| Context Length | 128 | 256 | 256 | 512 |
| Parameters (approx.) | 1.5M | 5.3M | 13.9M | 29.7M |

Parameter estimates assume standard GPT blocks, four-times-width feed-forward networks, learned positional embeddings and tied input/output weights.

### Recommended Initial Configuration

```yaml
model:
  name: minigpt-medium
  vocab_size: 8192
  context_length: 256
  hidden_size: 384
  num_layers: 6
  num_heads: 6
  intermediate_size: 1536
  dropout: 0.1
  bias: true
  tie_embeddings: true
  activation: gelu
  normalization: layernorm
  positional_encoding: learned
```

Start with the debug model to verify correctness. Train MiniGPT-M after confirming the complete pipeline works.

Larger models are optional and depend on measured memory consumption, training time and available compute.

---

## 11. Functional Requirements

### Module 1 — Dataset Preparation

#### Objective

Prepare high-quality text data for tokenizer training, language model pretraining and evaluation.

#### Initial Dataset

TinyStories:

https://huggingface.co/datasets/roneneldan/TinyStories

TinyStories is suitable for initial experiments with small language models.

#### Additional Optional Datasets

- WikiText
- Selected public-domain books
- Small domain-specific text datasets
- Custom instruction datasets

#### Functional Requirements

- Download datasets from Hugging Face.
- Load local text, JSON and JSONL files.
- Remove empty documents.
- Normalize Unicode text.
- Remove unnecessary whitespace.
- Detect duplicate documents.
- Filter invalid records.
- Maintain document boundaries.
- Create training, validation and test splits.
- Prevent data leakage between splits.
- Record dataset statistics.
- Save processed datasets locally.
- Record dataset source and license information.

#### Dataset Statistics

- Total documents
- Total characters
- Total tokens
- Average document length
- Duplicate records removed
- Training samples
- Validation samples
- Test samples

#### Acceptance Criteria

- Dataset preprocessing runs successfully.
- Training and evaluation splits are independent.
- Dataset statistics are saved.
- Processing is reproducible using a fixed random seed.

---

### Module 2 — Custom Tokenizer

#### Objective

Convert raw text into numerical token IDs that can be processed by the language model.

#### Tokenization Algorithm

Byte Pair Encoding (BPE).

#### Implementation Requirements

- Implement an educational BPE algorithm from scratch.
- Initialize a base vocabulary.
- Count adjacent token pairs.
- Merge frequently occurring pairs.
- Generate merge rules.
- Construct a vocabulary.
- Implement text encoding.
- Implement token decoding.
- Handle Unicode characters.
- Support special tokens.
- Save tokenizer configuration.
- Load previously trained tokenizers.

For larger datasets, Hugging Face Tokenizers may be used as an efficient byte-level BPE implementation.

#### Special Tokens

| Token | Purpose |
|---|---|
| `<bos>` | Beginning of sequence |
| `<eos>` | End of sequence |
| `<pad>` | Padding |
| `<unk>` | Unknown token, where applicable |
| `<user>` | User instruction |
| `<assistant>` | Assistant response |
| `<system>` | System instruction |

#### Tokenizer Configuration

```yaml
tokenizer:
  type: byte_level_bpe
  vocab_size: 8192
  min_frequency: 2
```

#### Tokenizer Evaluation

- Vocabulary size
- Encoding speed
- Decoding speed
- Tokens per document
- Characters per token
- Compression efficiency
- Round-trip encoding accuracy

#### Acceptance Criteria

- Tokenizer can encode and decode text.
- Token IDs remain within vocabulary bounds.
- Special tokens are handled correctly.
- Saved tokenizer produces identical tokenization after loading.
- Tokenizer is trained only on the training split.

---

### Module 3 — Dataset Loader

#### Objective

Prepare tokenized text for next-token prediction.

#### Example

```text
Original sequence:

[12, 45, 78, 92, 31]

Input:

[12, 45, 78, 92]

Target:

[45, 78, 92, 31]
```

#### Functional Requirements

- Implement PyTorch Dataset.
- Implement PyTorch DataLoader.
- Generate input and target sequences.
- Support fixed context lengths.
- Support document boundary tokens.
- Support shuffled training batches.
- Support deterministic validation batches.
- Support configurable batch sizes.
- Support memory-efficient token storage.
- Support optional padding and attention masks.

#### Acceptance Criteria

- Input and target shapes match.
- Targets are shifted by one token.
- No out-of-range token IDs are generated.
- Validation data is not used for training.

---

### Module 4 — Token Embeddings

#### Objective

Convert discrete token IDs into continuous vector representations.

#### Implementation

- Use a trainable embedding matrix.
- Support configurable vocabulary size.
- Support configurable embedding dimension.
- Initialize embedding weights.
- Support weight tying with the output layer.

#### Tensor Shapes

```text
Input token IDs: [Batch, Sequence]

Embedding output: [Batch, Sequence, Hidden Size]
```

#### Acceptance Criteria

- Embedding output has the expected shape.
- Embedding parameters receive gradients.
- Weight tying works correctly when enabled.

---

### Module 5 — Positional Encoding

#### Objective

Provide information about token order.

#### Baseline Implementation

Learned absolute positional embeddings.

#### Modern Architecture Experiment

Rotary Positional Embeddings (RoPE).

#### Functional Requirements

- Generate positional indices.
- Add learned positional embeddings to token embeddings.
- Support configurable context lengths.
- Implement RoPE as an alternative architecture.
- Apply RoPE to query and key vectors.
- Handle position offsets during cached inference.

#### Acceptance Criteria

- Position information is correctly represented.
- Context length limits are enforced.
- Cached generation uses correct positional offsets.

---

### Module 6 — Self-Attention

#### Objective

Allow each token to attend to relevant previous tokens.

#### Attention Formula

```text
Attention(Q, K, V) = Softmax(QKᵀ / sqrt(d_k))V
```

#### Functional Requirements

- Implement query projection.
- Implement key projection.
- Implement value projection.
- Calculate attention scores.
- Scale attention scores.
- Apply causal masking.
- Apply softmax.
- Compute weighted value vectors.
- Apply attention dropout.

#### Causal Attention Mask

```text
       T1 T2 T3 T4

T1      1  0  0  0
T2      1  1  0  0
T3      1  1  1  0
T4      1  1  1  1
```

A token must not access future tokens during language model training.

#### Acceptance Criteria

- Attention weights have valid dimensions.
- Future token information is blocked.
- Attention probabilities are numerically stable.
- Gradients propagate through Q, K and V projections.

---

### Module 7 — Multi-Head Attention

#### Objective

Allow the model to learn different relationships between tokens simultaneously.

#### Functional Requirements

- Split query, key and value tensors into multiple heads.
- Perform attention independently across heads.
- Concatenate attention outputs.
- Apply final output projection.
- Support configurable head counts.
- Validate that hidden size is divisible by head count.

#### Example Configuration

```text
Hidden size: 384
Attention heads: 6
Head dimension: 64
```

#### Acceptance Criteria

- Output shape matches the input hidden dimension.
- All attention heads receive gradients.
- Causal masking works across all heads.

---

### Module 8 — Feed-Forward Network

#### Objective

Transform token representations through nonlinear neural network layers.

#### Baseline Architecture

```text
Linear Projection
        ↓
GELU Activation
        ↓
Linear Projection
        ↓
Dropout
```

#### Functional Requirements

- Implement a two-layer feed-forward network.
- Support configurable intermediate dimensions.
- Implement GELU activation.
- Support dropout.
- Implement SwiGLU as an optional modern architecture.

#### Acceptance Criteria

- Input and output hidden dimensions match.
- Network supports backpropagation.
- Activation functions produce finite outputs.

---

### Module 9 — Normalization and Residual Connections

#### Objective

Improve training stability and gradient propagation.

#### Functional Requirements

- Implement LayerNorm-based Transformer blocks.
- Implement residual connections.
- Use pre-normalization architecture.
- Implement RMSNorm as an alternative.
- Support configurable normalization epsilon.

#### Acceptance Criteria

- Residual tensor dimensions match.
- Training gradients remain finite.
- Normalization behaves correctly on test inputs.

---

### Module 10 — Complete GPT Model

#### Objective

Combine all components into a complete decoder-only language model.

#### Functional Requirements

- Token embedding layer
- Positional embedding layer
- Multiple Transformer decoder blocks
- Final normalization layer
- Language modeling output head
- Configurable dropout
- Weight initialization
- Weight tying
- Parameter counting
- Forward propagation
- Cross-entropy loss calculation
- Model configuration validation
- Model saving and loading

#### Model Output

```text
Input:

[Batch, Sequence Length]

Output logits:

[Batch, Sequence Length, Vocabulary Size]
```

#### Acceptance Criteria

- Model forward pass works.
- Output logits have correct dimensions.
- Loss calculation works.
- Backpropagation produces valid gradients.
- Model can overfit a tiny training dataset as a correctness test.

---

## 12. Pretraining Engine

### Objective

Train MiniGPT to predict the next token in a sequence.

### Training Pipeline

```mermaid
flowchart TD
    A[Training Batch] --> B[Forward Pass]
    B --> C[Next Token Predictions]
    C --> D[Cross Entropy Loss]
    D --> E[Backpropagation]
    E --> F[Gradient Clipping]
    F --> G[Optimizer Update]
    G --> H[Learning Rate Scheduler]
    H --> I[Next Training Step]
```

### Functional Requirements

- Implement training loop.
- Implement validation loop.
- Calculate cross-entropy loss.
- Implement backpropagation.
- Use AdamW optimizer.
- Implement learning rate warmup.
- Implement cosine learning rate decay.
- Implement gradient clipping.
- Implement gradient accumulation.
- Support standard PyTorch mixed-precision training.
- Detect invalid losses and gradients.
- Save periodic checkpoints.
- Save best validation checkpoint.
- Resume interrupted training.
- Log training metrics.
- Generate periodic text samples.
- Support early stopping as an optional feature.
- Support reproducible random seeds.

### Initial Training Configuration

```yaml
training:
  seed: 42
  device: auto
  micro_batch_size: 4
  gradient_accumulation_steps: 8
  learning_rate: 0.0003
  min_learning_rate: 0.00003
  weight_decay: 0.1
  warmup_steps: 100
  max_steps: 5000
  max_grad_norm: 1.0
  precision: fp16
  eval_interval: 250
  checkpoint_interval: 500
  log_interval: 10
```

These are initial experimental values and must be adjusted based on actual training results.

### Training Metrics

- Training loss
- Validation loss
- Perplexity
- Learning rate
- Gradient norm
- Tokens processed
- Tokens per second
- Step duration
- Peak GPU memory
- Total training time

### Acceptance Criteria

- Training loss decreases on a controlled dataset.
- Model can complete a short training run.
- Validation runs without updating model parameters.
- Checkpoints can be saved and restored.
- Training resumes with optimizer and scheduler state.
- Training metrics are recorded.

---

## 13. Checkpoint Management

### Objective

Prevent training progress from being lost and enable reproducible experiments.

### Checkpoint Contents

- Model weights
- Optimizer state
- Scheduler state
- Mixed-precision scaler state
- Global training step
- Random number generator states
- Model configuration
- Training configuration
- Best validation loss
- Dataset and tokenizer identifiers

### Checkpoint Structure

```text
checkpoints/
├── latest.pt
├── best.pt
├── step_000500.pt
├── step_001000.pt
└── exported/
    ├── model.safetensors
    ├── config.json
    └── tokenizer.json
```

### Functional Requirements

- Save periodic checkpoints.
- Save the best-performing checkpoint.
- Resume interrupted training.
- Maintain checkpoint metadata.
- Export inference-only model weights.
- Remove old checkpoints according to retention settings.

### Acceptance Criteria

- Loaded model produces equivalent predictions.
- Training can resume from the recorded step.
- Inference export does not require optimizer states.

---

## 14. Supervised Fine-Tuning

### Objective

Adapt the pretrained model to follow simple instructions and generate structured responses.

### Dataset Format

```json
{
  "instruction": "Write a short story about a cat.",
  "input": "",
  "output": "Once upon a time, a small cat lived in a village."
}
```

### Chat Format

```text
<bos>
<user>
Write a short story about a cat.
<assistant>
Once upon a time, a small cat lived in a village.
<eos>
```

### Functional Requirements

- Load instruction datasets.
- Validate instruction-response records.
- Apply a consistent chat template.
- Tokenize conversations.
- Mask prompt tokens during response loss calculation.
- Support full-parameter fine-tuning.
- Support optional LoRA fine-tuning.
- Save fine-tuned checkpoints.
- Evaluate instruction-following behavior.
- Compare pretrained and fine-tuned outputs.

### Recommended Initial Dataset

A small, curated instruction dataset focused on simple tasks:

- Story generation
- Sentence completion
- Simple rewriting
- Basic question answering based on supplied context
- Short text formatting

Avoid expecting a small TinyStories-pretrained model to perform complex reasoning or general-purpose question answering.

### Acceptance Criteria

- Fine-tuning starts from pretrained weights.
- Prompt masking is applied correctly.
- Model learns the expected response format.
- Fine-tuned checkpoint can be loaded independently.
- Evaluation uses held-out instructions.

---

## 15. LoRA Fine-Tuning

### Objective

Understand parameter-efficient fine-tuning.

LoRA introduces trainable low-rank matrices while keeping the original model weights frozen.

```text
Original weight: W

Updated weight: W + BA
```

### Functional Requirements

- Implement a LoRA linear layer.
- Freeze original model weights.
- Configure LoRA rank.
- Configure scaling factor.
- Apply LoRA to selected attention projections.
- Train adapter parameters.
- Save adapter weights.
- Load adapter weights.
- Optionally merge adapters into the base model.

### Initial Configuration

```yaml
lora:
  enabled: false
  rank: 8
  alpha: 16
  dropout: 0.05
  target_modules:
    - q_proj
    - v_proj
```

### Evaluation

- Total trainable parameters
- Fine-tuning memory consumption
- Training time
- Validation loss
- Output quality
- Adapter file size

LoRA is an experimental learning feature. Full-parameter fine-tuning is the primary implementation for the initial small model.

---

## 16. Inference Engine

### Objective

Generate text using the trained MiniGPT model.

### Generation Pipeline

```mermaid
flowchart TD
    A[User Prompt] --> B[Tokenizer]
    B --> C[Model Forward Pass]
    C --> D[Next Token Logits]
    D --> E[Sampling Strategy]
    E --> F[Generated Token]
    F --> G{Stop Condition}
    G -->|No| C
    G -->|Yes| H[Decode and Return Text]
```

### Functional Requirements

- Load trained model.
- Load corresponding tokenizer.
- Accept text prompts.
- Generate tokens autoregressively.
- Support greedy decoding.
- Support temperature sampling.
- Support top-k sampling.
- Support top-p sampling.
- Support repetition penalty.
- Support maximum generation length.
- Stop generation on EOS token.
- Support custom stop sequences.
- Support streaming generation.
- Support deterministic generation with a random seed.
- Enforce context length limits.
- Return generation statistics.

### Generation Configuration

```yaml
generation:
  max_new_tokens: 128
  temperature: 0.8
  top_k: 40
  top_p: 0.95
  repetition_penalty: 1.1
  do_sample: true
  use_kv_cache: true
```

### Acceptance Criteria

- Model generates valid token IDs.
- Greedy decoding is deterministic.
- Sampling parameters are validated.
- Generation terminates correctly.
- Streaming produces the same final token sequence as non-streaming generation under equivalent deterministic settings.

---

## 17. KV Cache

### Objective

Avoid recomputing previously generated key and value representations during autoregressive inference.

### Without KV Cache

```text
Step 1: Process A
Step 2: Process A B
Step 3: Process A B C
Step 4: Process A B C D
```

### With KV Cache

```text
Step 1: Process A and cache K/V
Step 2: Process B using cached K/V
Step 3: Process C using cached K/V
Step 4: Process D using cached K/V
```

### Functional Requirements

- Store key and value tensors for each Transformer layer.
- Support initial prompt processing.
- Support incremental token generation.
- Append new key and value representations.
- Track current sequence position.
- Handle causal masks correctly.
- Reset cache between requests.
- Enforce maximum context length.
- Support generation with cache enabled or disabled.

### Acceptance Criteria

- Cached and uncached inference produce numerically equivalent logits within an appropriate tolerance.
- Greedy outputs match.
- Cache does not leak between requests.
- Memory consumption and generation throughput are measured.

KV caching is implemented using standard PyTorch operations. No custom CUDA programming is required.

---

## 18. Modern Transformer Architecture

After completing the baseline GPT model, MiniGPT supports experiments with modern Transformer components.

| Component | Baseline | Modern Alternative |
|---|---|---|
| Position Representation | Learned embeddings | RoPE |
| Normalization | LayerNorm | RMSNorm |
| Feed-Forward Network | GELU MLP | SwiGLU |
| Attention | Manual causal attention | Standard PyTorch SDPA |
| Output Projection | Configurable | Weight tying |

### Requirements

- Implement each component independently.
- Allow configuration-based switching.
- Preserve a working baseline architecture.
- Compare models under controlled training conditions.
- Record parameter counts for every configuration.

### Experimental Rules

- Change one major component at a time.
- Use the same dataset split.
- Use the same tokenizer.
- Compare similar parameter budgets where practical.
- Use equivalent training token budgets.
- Record validation loss and training throughput.

Standard PyTorch SDPA is optional in Version 1. Custom attention kernels are reserved for Version 2.

---

## 19. Model Evaluation

### Objective

Measure model quality, inference efficiency and training performance.

### Language Modeling Metrics

#### Cross-Entropy Loss

Measures how accurately the model predicts the next token.

#### Perplexity

```text
Perplexity = exp(Mean Token Cross-Entropy Loss)
```

Lower perplexity generally indicates better next-token prediction on the same evaluation dataset and tokenizer.

### Generation Evaluation

- Story coherence
- Grammar
- Repetition
- Prompt relevance
- Completion rate
- EOS behavior
- Instruction-following accuracy

### Inference Metrics

- Time to first token
- Inter-token latency
- End-to-end generation latency
- Output tokens per second
- Peak GPU memory
- Model loading time
- Model file size

### Training Metrics

- Training throughput
- Validation loss
- Training duration
- Peak memory usage
- Total tokens processed
- Trainable parameter count

### Evaluation Requirements

- Use held-out test data.
- Store evaluation prompts.
- Record generation parameters.
- Support fixed random seeds.
- Perform multiple benchmark runs.
- Separate warm-up runs from measured runs.
- Synchronize GPU execution when measuring GPU timings.
- Report average and percentile latency where appropriate.
- Save evaluation results as JSON and CSV.

---

## 20. Benchmarking Experiments

| Experiment | Metric |
|---|---|
| Debug vs Medium model | Training time and perplexity |
| Different vocabulary sizes | Tokenization efficiency |
| Different context lengths | Memory and throughput |
| FP32 vs FP16 | Training throughput and memory |
| Gradient accumulation settings | Memory and training stability |
| KV cache enabled vs disabled | Inference throughput and latency |
| LayerNorm vs RMSNorm | Validation loss and execution time |
| Learned positions vs RoPE | Model quality and generalization |
| GELU vs SwiGLU | Perplexity and parameter efficiency |
| Pretrained vs SFT model | Instruction-following quality |
| Full fine-tuning vs LoRA | Trainable parameters and memory |

### Benchmark Output Example

```json
{
  "model": "minigpt-medium",
  "parameters": 13900000,
  "validation_loss": null,
  "perplexity": null,
  "training_tokens_per_second": null,
  "inference_tokens_per_second": null,
  "first_token_latency_ms": null,
  "peak_gpu_memory_mb": null
}
```

Actual values must be collected from completed experiments.

---

## 21. Experiment Tracking

### Objective

Manage and compare training runs.

### Functional Requirements

- Generate unique experiment IDs.
- Record model configuration.
- Record training configuration.
- Record dataset information.
- Track training and validation loss.
- Track learning rate.
- Track gradient norms.
- Track throughput.
- Track GPU memory.
- Save generated text samples.
- Record checkpoint locations.
- Compare multiple experiments.

### Technology

TensorBoard, JSON and CSV.

### Experiment Structure

```text
experiments/
└── run_001/
    ├── config.yaml
    ├── metadata.json
    ├── training_metrics.csv
    ├── evaluation.json
    ├── generated_samples.json
    └── tensorboard/
```

---

## 22. Backend API

### Objective

Expose the trained model through a reusable HTTP API.

### Technology

- FastAPI
- Pydantic
- Uvicorn
- Server-Sent Events

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Health status |
| GET | /v1/models | Available models |
| GET | /v1/model/info | Model configuration |
| POST | /v1/completions | Text generation |
| POST | /v1/chat/completions | Instruction generation |
| POST | /v1/tokenize | Encode text |
| POST | /v1/detokenize | Decode token IDs |
| GET | /v1/experiments | List experiments |
| GET | /v1/experiments/{id} | Experiment details |
| GET | /v1/benchmarks | Benchmark results |

### Example Request

```json
{
  "model": "minigpt-medium",
  "prompt": "Once upon a time",
  "max_new_tokens": 100,
  "temperature": 0.8,
  "top_k": 40,
  "top_p": 0.95,
  "stream": false
}
```

### Example Response Structure

```json
{
  "model": "minigpt-medium",
  "generated_text": "...",
  "prompt_tokens": 5,
  "completion_tokens": 100,
  "generation_time_ms": null,
  "tokens_per_second": null,
  "finish_reason": "length"
}
```

### API Requirements

- Validate request parameters.
- Enforce context length limits.
- Enforce maximum generation length.
- Handle invalid prompts.
- Support streaming responses.
- Handle client disconnections.
- Limit concurrent inference requests.
- Return structured errors.
- Avoid exposing internal filesystem paths.
- Load the model once during server startup.

---

## 23. Frontend Playground

### Objective

Provide an interactive interface for testing MiniGPT and exploring model behavior.

### Technology

- Next.js
- TypeScript
- Tailwind CSS
- shadcn/ui
- Recharts

### Page 1 — Model Playground

Features:

- Prompt input
- Text completion mode
- Chat mode for fine-tuned models
- Streaming output
- Model selection
- Temperature control
- Top-k control
- Top-p control
- Maximum token control
- Repetition penalty control
- KV cache toggle
- Stop generation
- Regenerate response
- Copy output

### Page 2 — Tokenizer Visualizer

Features:

- Input text
- Display token IDs
- Display token boundaries
- Vocabulary information
- Token count
- Encoding and decoding demonstration
- Tokenization efficiency statistics

### Page 3 — Training Dashboard

Features:

- Training loss chart
- Validation loss chart
- Perplexity chart
- Learning rate chart
- GPU memory chart
- Training throughput chart
- Experiment selection
- Checkpoint information

### Page 4 — Benchmark Dashboard

Features:

- Model comparison
- Inference throughput comparison
- KV cache comparison
- Training precision comparison
- Memory usage comparison
- Model size comparison

### Page 5 — Model Information

Features:

- Architecture configuration
- Parameter count
- Number of Transformer layers
- Attention head count
- Context length
- Vocabulary size
- Training dataset
- Model limitations
- Model version

The frontend is implemented only after the training and inference pipelines are functional.

---

## 24. Project Folder Structure

```text
minigpt/
│
├── configs/
│   ├── debug.yaml
│   ├── small.yaml
│   ├── medium.yaml
│   ├── large.yaml
│   ├── modern.yaml
│   ├── training.yaml
│   ├── sft.yaml
│   └── generation.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── tokenized/
│   ├── download.py
│   ├── preprocess.py
│   ├── deduplicate.py
│   ├── split.py
│   └── dataset.py
│
├── tokenizer/
│   ├── __init__.py
│   ├── bpe.py
│   ├── train.py
│   ├── encode.py
│   ├── decode.py
│   ├── evaluate.py
│   └── special_tokens.py
│
├── model/
│   ├── __init__.py
│   ├── config.py
│   ├── embeddings.py
│   ├── positional.py
│   ├── attention.py
│   ├── feedforward.py
│   ├── normalization.py
│   ├── rope.py
│   ├── transformer.py
│   ├── gpt.py
│   └── initialization.py
│
├── training/
│   ├── __init__.py
│   ├── trainer.py
│   ├── pretrain.py
│   ├── sft.py
│   ├── lora.py
│   ├── optimizer.py
│   ├── scheduler.py
│   ├── checkpoint.py
│   └── metrics.py
│
├── inference/
│   ├── __init__.py
│   ├── loader.py
│   ├── generator.py
│   ├── sampling.py
│   ├── kv_cache.py
│   ├── streaming.py
│   └── stopping.py
│
├── evaluation/
│   ├── __init__.py
│   ├── loss.py
│   ├── perplexity.py
│   ├── generation.py
│   ├── benchmark.py
│   ├── latency.py
│   ├── throughput.py
│   └── memory.py
│
├── api/
│   ├── main.py
│   ├── schemas.py
│   ├── dependencies.py
│   └── routes/
│       ├── completion.py
│       ├── chat.py
│       ├── tokenizer.py
│       ├── models.py
│       └── experiments.py
│
├── frontend/
│   ├── app/
│   ├── components/
│   ├── hooks/
│   ├── lib/
│   └── types/
│
├── scripts/
│   ├── prepare_data.py
│   ├── train_tokenizer.py
│   ├── train_model.py
│   ├── finetune_model