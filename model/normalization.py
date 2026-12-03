"""Normalization and pre-normalized residual sublayers for MiniGPT."""

from __future__ import annotations

import torch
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


class RMSNorm(nn.Module):
    """Root-mean-square normalization with one learned scale per channel."""

    def __init__(self, config: GPTConfig, *, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(config.hidden_size))
        self.eps = eps

    def forward(self, hidden_states: Tensor) -> Tensor:
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape "
                "(batch_size, sequence_length, hidden_size)"
            )
        if getattr(self, 'kernel_backend', 'torch') == 'triton' and not self.training and not torch.is_grad_enabled():
            from inference.triton_kernels import rmsnorm
            return rmsnorm(hidden_states, self.weight, self.eps)
        normalized = hidden_states * torch.rsqrt(
            hidden_states.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return normalized * self.weight


def build_normalization(config: GPTConfig) -> nn.Module:
    """Construct the normalization selected by the model configuration."""
    if config.normalization.lower() == "rmsnorm":
        return RMSNorm(config)
    return LayerNorm(config)


class PreNormResidual(nn.Module):
    """Normalize inputs, apply a sublayer, and add its output residually.

    This wrapper is intended for attention or feed-forward modules. A decoder
    block can use one instance around each of those sublayers.
    """

    def __init__(self, config: GPTConfig, sublayer: nn.Module) -> None:
        super().__init__()
        self.norm = build_normalization(config)
        self.sublayer = sublayer

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Return ``hidden_states + sublayer(LayerNorm(hidden_states))``."""
        return hidden_states + self.sublayer(self.norm(hidden_states))
