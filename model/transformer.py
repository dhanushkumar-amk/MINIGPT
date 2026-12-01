"""Decoder blocks and complete decoder-only MiniGPT language model."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from model.attention import MultiHeadCausalSelfAttention
from model.config import GPTConfig
from model.embeddings import LearnedPositionalEmbedding, TokenEmbedding
from model.feedforward import FeedForward
from model.normalization import LayerNorm, PreNormResidual


class DecoderBlock(nn.Module):
    """One pre-norm Transformer decoder block."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attention = PreNormResidual(
            config,
            MultiHeadCausalSelfAttention(config),
        )
        self.feedforward = PreNormResidual(config, FeedForward(config))

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = self.attention(hidden_states)
        return self.feedforward(hidden_states)


class GPTModel(nn.Module):
    """A decoder-only Transformer that predicts a vocabulary distribution.

    Input token IDs have shape ``(batch_size, sequence_length)``. The returned
    logits have shape ``(batch_size, sequence_length, vocab_size)``; each
    position's logits predict the next token in an autoregressive pipeline.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        if config.positional_encoding.lower() != "learned":
            raise ValueError("GPTModel currently supports learned positional embeddings only")

        self.config = config
        self.token_embedding = TokenEmbedding(config)
        self.position_embedding = LearnedPositionalEmbedding(config)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            DecoderBlock(config) for _ in range(config.num_layers)
        )
        self.final_norm = LayerNorm(config)

        if config.tie_embeddings:
            self.output_head: nn.Linear | None = None
        else:
            self.output_head = nn.Linear(
                config.hidden_size,
                config.vocab_size,
                bias=config.bias,
            )

    def forward(self, token_ids: Tensor) -> Tensor:
        """Return next-token logits for each input position."""
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch_size, sequence_length)")
        if token_ids.shape[1] == 0:
            raise ValueError("sequence_length must be greater than zero")

        hidden_states = self.token_embedding(token_ids)
        hidden_states = hidden_states + self.position_embedding(token_ids)
        hidden_states = self.embedding_dropout(hidden_states)
        for block in self.blocks:
            hidden_states = block(hidden_states)
        hidden_states = self.final_norm(hidden_states)

        if self.output_head is None:
            return F.linear(hidden_states, self.token_embedding.embedding.weight)
        return self.output_head(hidden_states)

    def count_parameters(self, *, trainable_only: bool = False) -> int:
        """Count actual model parameters, optionally only trainable ones."""
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if not trainable_only or parameter.requires_grad
        )
