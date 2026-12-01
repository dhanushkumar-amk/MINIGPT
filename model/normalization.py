"""Normalization and pre-normalized residual sublayers for MiniGPT."""

from __future__ import annotations

from torch import Tensor, nn

from model.config import GPTConfig


class LayerNorm(nn.Module):
    """Apply learned LayerNorm over the hidden-size dimension."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        if config.normalization.lower() != "layernorm":
            raise ValueError(
                f"unsupported normalization {config.normalization!r}; "
                "this component implements layernorm"
            )
        self.normalization = nn.LayerNorm(
            normalized_shape=config.hidden_size,
            elementwise_affine=True,
            bias=config.bias,
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Normalize each token vector independently."""
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape "
                "(batch_size, sequence_length, hidden_size)"
            )
        return self.normalization(hidden_states)


class PreNormResidual(nn.Module):
    """Normalize inputs, apply a sublayer, and add its output residually.

    This wrapper is intended for attention or feed-forward modules. A decoder
    block can use one instance around each of those sublayers.
    """

    def __init__(self, config: GPTConfig, sublayer: nn.Module) -> None:
        super().__init__()
        self.norm = LayerNorm(config)
        self.sublayer = sublayer

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Return ``hidden_states + sublayer(LayerNorm(hidden_states))``."""
        return hidden_states + self.sublayer(self.norm(hidden_states))
