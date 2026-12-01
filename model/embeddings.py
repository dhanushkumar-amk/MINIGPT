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
