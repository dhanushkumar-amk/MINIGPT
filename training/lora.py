"""Low-Rank Adaptation (LoRA) layers and helpers for MiniGPT."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from model.attention import MultiHeadCausalSelfAttention


class LoRALinear(nn.Module):
    """Frozen linear projection plus trainable low-rank update matrices."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0 or rank > min(base.in_features, base.out_features):
            raise ValueError("rank must be positive and no larger than either projection dimension")
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.dropout = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: Tensor) -> Tensor:
        update = F.linear(F.linear(self.dropout(inputs), self.lora_A), self.lora_B)
        return self.base(inputs) + update * self.scaling


def apply_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> nn.Module:
    """Freeze the model and add LoRA adapters to attention QKV/output layers."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    attention_modules = [
        module
        for module in model.modules()
        if isinstance(module, MultiHeadCausalSelfAttention)
    ]
    if not attention_modules:
        raise ValueError("model contains no MultiHeadCausalSelfAttention modules")

    for module in attention_modules:
        if isinstance(module.qkv, LoRALinear) or isinstance(module.output, LoRALinear):
            raise ValueError("LoRA adapters are already applied to this model")
        module.qkv = LoRALinear(module.qkv, rank=rank, alpha=alpha, dropout=dropout)
        module.output = LoRALinear(module.output, rank=rank, alpha=alpha, dropout=dropout)
    return model


def parameter_counts(model: nn.Module) -> dict[str, int | float]:
    """Return trainable/total parameter counts and trainable fraction."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_fraction": trainable / total if total else 0.0,
    }


def save_lora_adapter(
    path: str | Path,
    model: nn.Module,
    *,
    base_checkpoint: str,
    rank: int,
    alpha: float,
    experiment_id: str | None = None,
) -> Path:
    """Save just LoRA matrices and their base-model reference."""
    adapters = {
        name: {
            "lora_A": module.lora_A.detach().cpu(),
            "lora_B": module.lora_B.detach().cpu(),
        }
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    }
    if not adapters:
        raise ValueError("model has no LoRA adapters to save")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "rank": rank,
            "alpha": alpha,
            "base_checkpoint": base_checkpoint,
            "experiment_id": experiment_id,
            "adapters": adapters,
            "parameters": parameter_counts(model),
        },
        destination,
    )
    return destination


def load_lora_adapter(model: nn.Module, path: str | Path) -> dict[str, Any]:
    """Load saved adapter matrices into a model with matching LoRA layers."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    current = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    }
    if set(payload["adapters"]) != set(current):
        raise ValueError("saved adapter modules do not match the model")
    with torch.no_grad():
        for name, state in payload["adapters"].items():
            current[name].lora_A.copy_(state["lora_A"])
            current[name].lora_B.copy_(state["lora_B"])
    return payload
