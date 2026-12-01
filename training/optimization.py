"""AdamW optimizer and warmup/cosine learning-rate schedule."""

from __future__ import annotations

import math

from torch import nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR


def create_adamw(
    model: nn.Module,
    *,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    epsilon: float = 1e-8,
) -> AdamW:
    """Create AdamW, applying weight decay only to matrix-like parameters."""
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    decay_parameters: list[nn.Parameter] = []
    no_decay_parameters: list[nn.Parameter] = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim >= 2:
            decay_parameters.append(parameter)
        else:
            no_decay_parameters.append(parameter)

    groups = []
    if decay_parameters:
        groups.append({"params": decay_parameters, "weight_decay": weight_decay})
    if no_decay_parameters:
        groups.append({"params": no_decay_parameters, "weight_decay": 0.0})
    if not groups:
        raise ValueError("model has no trainable parameters")

    return AdamW(groups, lr=learning_rate, betas=betas, eps=epsilon)


def create_warmup_cosine_scheduler(
    optimizer: Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    min_learning_rate: float = 0.0,
) -> LambdaLR:
    """Create linear warmup followed by cosine decay to a minimum LR.

    Call ``scheduler.step()`` once after each optimizer update. The schedule
    stops decaying after ``total_steps`` and remains at the minimum LR.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError("warmup_steps must be in [0, total_steps)")
    if min_learning_rate < 0:
        raise ValueError("min_learning_rate cannot be negative")

    base_lrs = [group["lr"] for group in optimizer.param_groups]
    if any(min_learning_rate > base_lr for base_lr in base_lrs):
        raise ValueError("min_learning_rate cannot exceed an optimizer base learning rate")

    def make_multiplier(base_lr: float):
        def multiplier(step: int) -> float:
            if warmup_steps and step < warmup_steps:
                return (step + 1) / warmup_steps
            decay_steps = total_steps - warmup_steps
            progress = min(max(step - warmup_steps, 0) / decay_steps, 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            learning_rate = min_learning_rate + (base_lr - min_learning_rate) * cosine
            return learning_rate / base_lr

        return multiplier

    return LambdaLR(optimizer, [make_multiplier(base_lr) for base_lr in base_lrs])
