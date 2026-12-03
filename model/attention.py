"""Self-attention components for MiniGPT."""

from __future__ import annotations

import math

from model.cache import LayerCache

import torch
from torch import Tensor, nn
from torch.nn import functional as F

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


class MultiHeadCausalSelfAttention(nn.Module):
    """Causal self-attention split into parallel attention heads.

    Each head attends over the same sequence using a separate slice of the
    query, key, and value projections. The head outputs are concatenated and
    projected back to ``hidden_size``.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_size = config.hidden_size // config.num_heads
        self.num_kv_heads = config.num_kv_heads or config.num_heads
        self.kv_width = self.num_kv_heads * self.head_size
        self.context_length = config.context_length
        self.positional_encoding = config.positional_encoding.lower()
        self.attention_backend = config.attention_backend.lower()

        self.qkv = nn.Linear(
            self.hidden_size,
            self.hidden_size + 2 * self.kv_width,
            bias=config.bias,
        )
        self.output = nn.Linear(self.hidden_size, self.hidden_size, bias=config.bias)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(
                    config.context_length,
                    config.context_length,
                    dtype=torch.bool,
                )
            ),
            persistent=False,
        )

    def forward(
        self,
        hidden_states: Tensor,
        *,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        """Apply causal attention independently across all configured heads."""
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape "
                "(batch_size, sequence_length, hidden_size)"
            )
        batch_size, sequence_length, hidden_size = hidden_states.shape
        if sequence_length == 0:
            raise ValueError("sequence_length must be greater than zero")
        if sequence_length > self.context_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds configured context length "
                f"{self.context_length}"
            )
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"last dimension must equal hidden_size={self.hidden_size}, got {hidden_size}"
            )

        query, key, value = self.qkv(hidden_states).split((self.hidden_size, self.kv_width, self.kv_width), dim=-1)

        def split_heads(tensor: Tensor) -> Tensor:
            return tensor.view(
                batch_size,
                sequence_length,
                tensor.shape[-1] // self.head_size,
                self.head_size,
            ).transpose(1, 2)

        query = split_heads(query)
        key = split_heads(key)
        value = split_heads(value)
        past_length = 0
        if past_key_value is not None:
            if isinstance(past_key_value, LayerCache) and past_key_value.length == 0:
                past_length = 0
            else:
                past_length = past_key_value[0].shape[2]
            past_key, past_value = (key[:, :, :0], value[:, :, :0]) if past_length == 0 else (past_key_value[0], past_key_value[1])
            if past_key.shape[:2] != (batch_size, self.num_kv_heads):
                raise ValueError("cached key batch/head dimensions do not match input")
            if past_key.shape[-1] != self.head_size or past_value.shape != past_key.shape:
                raise ValueError("cached key/value dimensions do not match attention")
            past_length = past_key.shape[2]
        if self.positional_encoding == "rope":
            query, key = self._apply_rope(query, key, start_position=past_length)
        if past_key_value is not None:
            if isinstance(past_key_value, LayerCache):
                key, value = past_key_value.append(key, value)
            else:
                past_key, past_value = past_key_value
                key = torch.cat((past_key, key), dim=2)
                value = torch.cat((past_value, value), dim=2)
        if past_length + sequence_length > self.context_length:
            raise ValueError("cached sequence exceeds configured context length")

        cached_key, cached_value = key, value
        groups = self.num_heads // self.num_kv_heads
        if groups > 1:
            key = key.repeat_interleave(groups, dim=1)
            value = value.repeat_interleave(groups, dim=1)

        query_positions = torch.arange(past_length, past_length + sequence_length, device=hidden_states.device)
        key_positions = torch.arange(past_length + sequence_length, device=hidden_states.device)
        mask = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        if self.attention_backend == "sdpa":
            attended = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=mask,
                dropout_p=self.attention_dropout.p if self.training else 0.0,
            )
        else:
            scores = query @ key.transpose(-2, -1) / math.sqrt(self.head_size)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=-1)
            weights = self.attention_dropout(weights)
            attended = weights @ value
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size,
            sequence_length,
            self.hidden_size,
        )
        output = self.residual_dropout(self.output(attended))
        if use_cache:
            return output, past_key_value if isinstance(past_key_value, LayerCache) else (cached_key, cached_value)
        return output

    def _apply_rope(
        self,
        query: Tensor,
        key: Tensor,
        *,
        start_position: int,
    ) -> tuple[Tensor, Tensor]:
        """Rotate query/key feature pairs using absolute sequence positions."""
        positions = torch.arange(
            start_position,
            start_position + query.shape[2],
            device=query.device,
            dtype=torch.float32,
        )
        frequencies = torch.arange(
            0, self.head_size, 2, device=query.device, dtype=torch.float32
        ) / self.head_size
        inverse_frequencies = 1.0 / (10000.0**frequencies)
        angles = positions[:, None] * inverse_frequencies[None, :]
        cosine = angles.cos().to(dtype=query.dtype)[None, None, :, :]
        sine = angles.sin().to(dtype=query.dtype)[None, None, :, :]

        def rotate(tensor: Tensor) -> Tensor:
            even = tensor[..., 0::2]
            odd = tensor[..., 1::2]
            return torch.stack(
                (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
            ).flatten(-2)

        return rotate(query), rotate(key)
