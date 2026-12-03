"""Decoder blocks and complete decoder-only MiniGPT language model."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from model.attention import MultiHeadCausalSelfAttention
from model.config import GPTConfig
from model.embeddings import LearnedPositionalEmbedding, TokenEmbedding
from model.feedforward import FeedForward
from model.normalization import PreNormResidual, build_normalization


class DecoderBlock(nn.Module):
    """One pre-norm Transformer decoder block."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attention = PreNormResidual(
            config,
            MultiHeadCausalSelfAttention(config),
        )
        self.feedforward = PreNormResidual(config, FeedForward(config))

    def forward(
        self,
        hidden_states: Tensor,
        *,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        normalized = self.attention.norm(hidden_states)
        if use_cache:
            attended, present = self.attention.sublayer(
                normalized,
                past_key_value=past_key_value,
                use_cache=True,
            )
        else:
            attended = self.attention.sublayer(
                normalized,
                past_key_value=past_key_value,
                use_cache=False,
            )
            present = None
        hidden_states = hidden_states + attended
        hidden_states = self.feedforward(hidden_states)
        if use_cache:
            return hidden_states, present
        return hidden_states


class GPTModel(nn.Module):
    """A decoder-only Transformer that predicts a vocabulary distribution.

    Input token IDs have shape ``(batch_size, sequence_length)``. The returned
    logits have shape ``(batch_size, sequence_length, vocab_size)``; each
    position's logits predict the next token in an autoregressive pipeline.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = TokenEmbedding(config)
        self.position_embedding = (
            LearnedPositionalEmbedding(config)
            if config.positional_encoding.lower() == "learned"
            else None
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            DecoderBlock(config) for _ in range(config.num_layers)
        )
        self.final_norm = build_normalization(config)

        if config.tie_embeddings:
            self.output_head: nn.Linear | None = None
        else:
            self.output_head = nn.Linear(
                config.hidden_size,
                config.vocab_size,
                bias=config.bias,
            )

        self.apply(self._initialize_weights)
        # These projections feed directly into residual streams. Scaling them
        # by depth keeps activation magnitudes stable as decoder blocks stack.
        residual_std = 0.02 / (2 * config.num_layers) ** 0.5
        for block in self.blocks:
            nn.init.normal_(block.attention.sublayer.output.weight, mean=0.0, std=residual_std)
            feedforward = block.feedforward.sublayer
            if feedforward.network is not None:
                output_projection = feedforward.network[2]
            else:
                output_projection = feedforward.output
            assert isinstance(output_projection, nn.Linear)
            nn.init.normal_(output_projection.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        """Initialize GPT embeddings and linear layers with a stable small scale."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        token_ids: Tensor,
        *,
        past_key_values: tuple[tuple[Tensor, Tensor], ...] | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[tuple[Tensor, Tensor], ...]]:
        """Return next-token logits and optionally per-layer attention caches."""
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch_size, sequence_length)")
        if token_ids.shape[1] == 0:
            raise ValueError("sequence_length must be greater than zero")

        if past_key_values is not None and len(past_key_values) != len(self.blocks):
            raise ValueError("past_key_values must contain one key/value pair per block")
        start_position = 0
        if past_key_values is not None:
            start_position = getattr(past_key_values[0], "length", None)
            if start_position is None:
                start_position = past_key_values[0][0].shape[2]
        hidden_states = self.token_embedding(token_ids)
        if self.position_embedding is not None:
            hidden_states = hidden_states + self.position_embedding(
                token_ids, start_position=start_position
            )
        hidden_states = self.embedding_dropout(hidden_states)
        presents: list[tuple[Tensor, Tensor]] = []
        for index, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[index]
            if use_cache:
                hidden_states, present = block(
                    hidden_states,
                    past_key_value=past,
                    use_cache=True,
                )
                presents.append(present)
            else:
                hidden_states = block(
                    hidden_states,
                    past_key_value=past,
                    use_cache=False,
                )
        hidden_states = self.final_norm(hidden_states)

        if self.output_head is None:
            logits = F.linear(hidden_states, self.token_embedding.embedding.weight)
        else:
            logits = self.output_head(hidden_states)
        if use_cache:
            return logits, tuple(presents)
        return logits

    def count_parameters(self, *, trainable_only: bool = False) -> int:
        """Count actual model parameters, optionally only trainable ones."""
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if not trainable_only or parameter.requires_grad
        )
