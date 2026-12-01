"""Self-attention components for MiniGPT."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from model.config import GPTConfig


class CausalSelfAttention(nn.Module):
    """Single-head causal self-attention.

    For every sequence position, this layer computes queries, keys, and values
    from the input. Its causal mask prevents a position from using information
    from any later position. Input and output shapes are both
    ``(batch_size, sequence_length, hidden_size)``.

    Multi-head splitting is intentionally left for a separate component.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.context_length = config.context_length
        self.query = nn.Linear(hidden_size, hidden_size, bias=config.bias)
        self.key = nn.Linear(hidden_size, hidden_size, bias=config.bias)
        self.value = nn.Linear(hidden_size, hidden_size, bias=config.bias)
        self.output = nn.Linear(hidden_size, hidden_size, bias=config.bias)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.context_length, config.context_length, dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Apply masked self-attention to a batch of hidden-state sequences."""
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape "
                "(batch_size, sequence_length, hidden_size)"
            )
        _, sequence_length, hidden_size = hidden_states.shape
        if sequence_length == 0:
            raise ValueError("sequence_length must be greater than zero")
        if sequence_length > self.context_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds configured context length "
                f"{self.context_length}"
            )
        if hidden_size != self.query.in_features:
            raise ValueError(
                f"last dimension must equal hidden_size={self.query.in_features}, "
                f"got {hidden_size}"
            )

        query = self.query(hidden_states)
        key = self.key(hidden_states)
        value = self.value(hidden_states)

        scores = query @ key.transpose(-2, -1) / math.sqrt(hidden_size)
        mask = self.causal_mask[:sequence_length, :sequence_length]
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weights = self.attention_dropout(weights)

        attended = weights @ value
        return self.residual_dropout(self.output(attended))
