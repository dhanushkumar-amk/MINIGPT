"""Embedding layers for MiniGPT."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from model.config import GPTConfig


class TokenEmbedding(nn.Module):
    """Map vocabulary token IDs to learned hidden-size vectors.

    Args:
        config: Model settings that provide vocabulary and hidden dimensions.

    Input:
        ``token_ids`` with shape ``(batch_size, sequence_length)`` and an
        integer dtype such as ``torch.long``.

    Output:
        Embeddings with shape ``(batch_size, sequence_length, hidden_size)``.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
        )

    def forward(self, token_ids: Tensor) -> Tensor:
        """Look up the learned vector for each token ID."""
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("token_ids must have an integer dtype (int32 or int64)")
        return self.embedding(token_ids)


class LearnedPositionalEmbedding(nn.Module):
    """Look up a trainable vector for each sequence position.

    The position IDs are generated from the input sequence length. The result
    has shape ``(1, sequence_length, hidden_size)`` and can be added to token
    embeddings shaped ``(batch_size, sequence_length, hidden_size)``.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.context_length = config.context_length
        self.hidden_size = config.hidden_size
        self.embedding = nn.Embedding(
            num_embeddings=config.context_length,
            embedding_dim=config.hidden_size,
        )

    def forward(self, token_ids: Tensor, *, start_position: int = 0) -> Tensor:
        """Return learned position vectors, optionally starting after a cache."""
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch_size, sequence_length)")
        sequence_length = token_ids.shape[1]
        if start_position < 0 or start_position + sequence_length > self.context_length:
            raise ValueError(
                f"positions {start_position}:{start_position + sequence_length} exceed "
                f"configured context length {self.context_length}"
            )
        positions = torch.arange(
            start_position, start_position + sequence_length, device=token_ids.device
        )
        return self.embedding(positions).unsqueeze(0)
