"""Position-wise feed-forward network used in each Transformer block."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from model.config import GPTConfig


class FeedForward(nn.Module):
    """Apply a two-layer MLP independently to every sequence position.

    The network maps ``hidden_size`` to ``intermediate_size``, applies the
    configured activation and dropout, then maps back to ``hidden_size``.
    Input and output shapes are ``(batch_size, sequence_length, hidden_size)``.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        activation = config.activation.lower()
        if activation == "gelu":
            activation_layer: nn.Module = nn.GELU()
        elif activation == "relu":
            activation_layer = nn.ReLU()
        elif activation == "silu":
            activation_layer = nn.SiLU()
        else:
            raise ValueError(
                f"unsupported feed-forward activation {config.activation!r}; "
                "supported activations are gelu, relu, and silu"
            )

        self.network: nn.Sequential | None = None
        self.gate: nn.Linear | None = None
        self.value: nn.Linear | None = None
        self.output: nn.Linear | None = None
        self.dropout: nn.Dropout | None = None
        if config.feedforward_type.lower() == "mlp":
            self.network = nn.Sequential(
                nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias),
                activation_layer,
                nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias),
                nn.Dropout(config.dropout),
            )
        else:
            self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
            self.value = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.bias)
            self.output = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.bias)
            self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Transform hidden states position-wise without mixing positions."""
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape "
                "(batch_size, sequence_length, hidden_size)"
            )
        if self.network is not None:
            return self.network(hidden_states)
        assert self.gate is not None and self.value is not None
        assert self.output is not None and self.dropout is not None
        if getattr(self, 'kernel_backend', 'torch') == 'triton' and not self.training and not torch.is_grad_enabled():
            from inference.triton_kernels import swiglu
            gated = swiglu(self.gate(hidden_states), self.value(hidden_states))
        else:
            gated = torch.nn.functional.silu(self.gate(hidden_states)) * self.value(hidden_states)
        return self.dropout(self.output(gated))
