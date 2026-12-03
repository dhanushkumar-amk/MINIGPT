"""Saving and restoring MiniGPT training checkpoints."""

from __future__ import annotations

import random
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler | None = None,
    scaler: Any | None = None,
    epoch: int,
    global_step: int,
    micro_batches: int,
    in_epoch: bool,
    model_config: dict[str, Any] | None = None,
    metrics: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save model, optimization, progress, and RNG state for resuming."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "epoch": epoch,
        "global_step": global_step,
        "micro_batches": micro_batches,
        "in_epoch": in_epoch,
        "model_config": model_config,
        "metrics": metrics or [],
        "extra": extra or {},
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    # A failed write must not destroy the previous resumable checkpoint.
    descriptor, temporary = tempfile.mkstemp(dir=destination.parent, suffix='.tmp')
    os.close(descriptor)
    try:
        torch.save(state, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler | None = None,
    scaler: Any | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore training state and RNGs; return saved progress metadata."""
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # Compatibility with older PyTorch releases.
        checkpoint = torch.load(path, map_location=map_location)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer_state = checkpoint.get("optimizer_state_dict")
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    rng_state = checkpoint.get("rng_state", {})
    if rng_state.get("python") is not None:
        random.setstate(rng_state["python"])
    if rng_state.get("numpy") is not None:
        np.random.set_state(rng_state["numpy"])
    if rng_state.get("torch") is not None:
        torch.set_rng_state(rng_state["torch"].cpu())
    if torch.cuda.is_available() and rng_state.get("cuda") is not None:
        # Checkpoints may be loaded with map_location=cuda; CUDA generator
        # states themselves must still be restored from CPU byte tensors.
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in rng_state["cuda"]]
        )

    return {
        "epoch": int(checkpoint.get("epoch", 0)),
        "global_step": int(checkpoint.get("global_step", 0)),
        "micro_batches": int(checkpoint.get("micro_batches", 0)),
        "in_epoch": bool(checkpoint.get("in_epoch", False)),
        "model_config": checkpoint.get("model_config"),
        "metrics": checkpoint.get("metrics", []),
        "extra": checkpoint.get("extra", {}),
    }
