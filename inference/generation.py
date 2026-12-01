"""Autoregressive text generation for MiniGPT models."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from model import GPTModel
from tokenizer.bpe import BytePairTokenizer


def _sample_next(
    logits: Tensor,
    sequences: Tensor,
    *,
    temperature: float,
    top_k: int | None,
    top_p: float,
    repetition_penalty: float,
    generator: torch.Generator | None,
) -> Tensor:
    logits = logits.float().clone()
    if repetition_penalty != 1.0:
        for batch_index, sequence in enumerate(sequences):
            seen = sequence.unique()
            values = logits[batch_index, seen]
            logits[batch_index, seen] = torch.where(
                values < 0, values * repetition_penalty, values / repetition_penalty
            )
    if temperature == 0:
        return logits.argmax(dim=-1)

    logits /= temperature
    if top_k is not None and top_k < logits.shape[-1]:
        threshold = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < threshold, -torch.inf)
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cumulative_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
        logits = torch.full_like(logits, -torch.inf).scatter(1, sorted_indices, sorted_logits)
    probabilities = F.softmax(logits, dim=-1)
    return torch.multinomial(probabilities, num_samples=1, generator=generator).squeeze(1)


@torch.inference_mode()
def generate_tokens(
    model: GPTModel,
    input_ids: Tensor,
    *,
    max_new_tokens: int,
    eos_token_id: int | None = None,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    generator: torch.Generator | None = None,
    use_cache: bool = True,
) -> Tensor:
    """Generate tokens with temperature, top-k/top-p and repetition controls.

    Temperature zero selects greedy decoding. The returned tensor includes the
    prompt and generation. Generation stops after ``max_new_tokens``, when EOS
    is generated for every batch item, or when the model context is full.
    """
    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (batch_size, nonzero sequence_length)")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if temperature < 0:
        raise ValueError("temperature must be nonnegative")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive when specified")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be positive")
    context_length = model.config.context_length
    if input_ids.shape[1] > context_length:
        raise ValueError("prompt exceeds the model context length")

    was_training = model.training
    model.eval()
    generated = input_ids
    past_key_values: tuple[tuple[Tensor, Tensor], ...] | None = None
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    try:
        # The new-token limit is independent of the prompt size, but the model
        # cannot process a sequence longer than its configured context window.
        steps = min(max_new_tokens, context_length - input_ids.shape[1])
        for _ in range(steps):
            if use_cache:
                if past_key_values is None:
                    model_output = model(generated, use_cache=True)
                else:
                    model_output = model(
                        generated[:, -1:],
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                logits, past_key_values = model_output
            else:
                logits = model(generated[:, -context_length:])
            logits = logits[:, -1, :]
            next_ids = _sample_next(
                logits,
                generated,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                generator=generator,
            )
            if eos_token_id is not None:
                # Keep finished batch rows stable while the remaining rows
                # continue. A single prompt stops immediately on EOS.
                next_ids = torch.where(finished, eos_token_id, next_ids)
                finished |= next_ids.eq(eos_token_id)
            generated = torch.cat((generated, next_ids.unsqueeze(1)), dim=1)
            if eos_token_id is not None and bool(finished.all()):
                break
    finally:
        model.train(was_training)
    return generated


@torch.inference_mode()
def generate_text(
    model: GPTModel,
    tokenizer: BytePairTokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    generator: torch.Generator | None = None,
    use_cache: bool = True,
) -> str:
    """Encode a prompt, generate a continuation, and decode only new tokens."""
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt)
    prompt_ids = prompt_ids[-model.config.context_length :]
    if not prompt_ids:
        prompt_ids = [tokenizer.special_to_id["<bos>"]]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output_ids = generate_tokens(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.special_to_id.get("<eos>"),
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        generator=generator,
        use_cache=use_cache,
    )
    return tokenizer.decode(output_ids[0, len(prompt_ids) :].tolist(), skip_special_tokens=True)
