"""Autoregressive text generation for MiniGPT models."""

from __future__ import annotations

import torch
from torch import Tensor

from model import GPTModel
from tokenizer.bpe import BytePairTokenizer


@torch.inference_mode()
def generate_tokens(
    model: GPTModel,
    input_ids: Tensor,
    *,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> Tensor:
    """Append greedy next-token predictions to a batch of prompt token IDs.

    The model is evaluated from the complete context on each decoding step.
    The returned tensor includes both the prompt and generated tokens.
    """
    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (batch_size, nonzero sequence_length)")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    context_length = model.config.context_length
    if input_ids.shape[1] > context_length:
        raise ValueError("prompt exceeds the model context length")

    was_training = model.training
    model.eval()
    generated = input_ids
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    try:
        for _ in range(min(max_new_tokens, context_length - input_ids.shape[1])):
            logits = model(generated[:, -context_length:, :]) if generated.ndim == 3 else model(generated[:, -context_length:])
            next_ids = logits[:, -1, :].argmax(dim=-1)
            if eos_token_id is not None:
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
) -> str:
    """Encode a prompt, greedily generate, and decode only the continuation."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt)
    if len(prompt_ids) > model.config.context_length:
        prompt_ids = prompt_ids[-model.config.context_length :]
    if not prompt_ids:
        prompt_ids = [tokenizer.special_to_id["<bos>"]]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output_ids = generate_tokens(
        model,
        input_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.special_to_id.get("<eos>"),
    )
    return tokenizer.decode(output_ids[0, len(prompt_ids) :].tolist(), skip_special_tokens=True)
