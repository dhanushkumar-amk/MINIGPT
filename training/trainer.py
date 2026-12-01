"""Basic autoregressive training loop and validation-loss calculation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
import warnings

import torch
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


@dataclass(frozen=True)
class EpochMetrics:
    """Average token-level losses recorded for one epoch."""

    epoch: int
    train_loss: float
    validation_loss: float


class Trainer:
    """Train a next-token language model and calculate validation loss.

    Batches must be ``(input_ids, target_ids)`` tensors with matching shapes.
    The model must return logits shaped ``(batch, sequence, vocabulary)``.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        *,
        device: str | torch.device = "auto",
        scheduler: LRScheduler | None = None,
        max_grad_norm: float | None = 1.0,
        gradient_accumulation_steps: int = 1,
        precision: str = "auto",
    ) -> None:
        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive or None")
        if gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        if str(device) == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.max_grad_norm = max_grad_norm
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.precision = self._resolve_precision(precision)
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.device.type == "cuda" and self.precision == "fp16",
        )
        self.loss_function = nn.CrossEntropyLoss()

    def _resolve_precision(self, precision: str) -> str:
        precision = precision.lower()
        supported = {"auto", "fp32", "no", "fp16", "bf16"}
        if precision not in supported:
            raise ValueError(f"precision must be one of {', '.join(sorted(supported))}")
        if precision in {"fp32", "no"}:
            return "fp32"
        if precision == "auto":
            if self.device.type == "cuda":
                return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
            return "fp32"
        if precision == "fp16" and self.device.type != "cuda":
            warnings.warn(
                "fp16 autocast requires CUDA; using fp32 on this device",
                RuntimeWarning,
                stacklevel=2,
            )
            return "fp32"
        if precision == "bf16" and self.device.type == "cuda":
            if not torch.cuda.is_bf16_supported():
                raise ValueError("CUDA bfloat16 is not supported by the current GPU")
        return precision

    def _autocast(self):
        if self.precision == "fp32":
            return torch.autocast(device_type=self.device.type, enabled=False)
        dtype = torch.float16 if self.precision == "fp16" else torch.bfloat16
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def _optimizer_update(self, accumulated_tokens: int) -> None:
        """Normalize accumulated gradients, clip them, and update parameters."""
        self.scaler.unscale_(self.optimizer)
        scale = 1.0 / accumulated_tokens
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(scale)
        if self.max_grad_norm is not None:
            clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

        old_scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        # A reduced scale means GradScaler skipped the optimizer step due to
        # non-finite gradients; keep the scheduler in sync with real updates.
        if self.scheduler is not None and (
            not self.scaler.is_enabled() or self.scaler.get_scale() >= old_scale
        ):
            self.scheduler.step()

    def _batch_loss(self, input_ids: Tensor, target_ids: Tensor) -> Tensor:
        if input_ids.shape != target_ids.shape:
            raise ValueError(
                "input_ids and target_ids must have matching batch and sequence shapes"
            )
        logits = self.model(input_ids)
        if logits.ndim != 3 or logits.shape[:2] != target_ids.shape:
            raise ValueError(
                "model logits must have shape "
                "(batch_size, sequence_length, vocab_size) matching the targets"
            )
        return self.loss_function(
            logits.reshape(-1, logits.shape[-1]),
            target_ids.reshape(-1),
        )

    def train_epoch(
        self,
        train_loader: Iterable[tuple[Tensor, Tensor]],
        *,
        max_steps: int | None = None,
    ) -> float:
        """Run optimizer updates over training batches and return mean loss."""
        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive when provided")

        self.model.train()
        total_loss = 0.0
        total_tokens = 0
        micro_batches = 0
        accumulated_micro_batches = 0
        accumulated_tokens = 0
        self.optimizer.zero_grad(set_to_none=True)

        for input_ids, target_ids in train_loader:
            input_ids = input_ids.to(self.device, dtype=torch.long)
            target_ids = target_ids.to(self.device, dtype=torch.long)

            with self._autocast():
                loss = self._batch_loss(input_ids, target_ids)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite training loss at micro-batch {micro_batches + 1}"
                )

            token_count = target_ids.numel()
            self.scaler.scale(loss * token_count).backward()
            accumulated_tokens += token_count
            accumulated_micro_batches += 1

            total_loss += loss.detach().item() * token_count
            total_tokens += token_count
            micro_batches += 1

            if accumulated_micro_batches == self.gradient_accumulation_steps:
                self._optimizer_update(accumulated_tokens)
                self.optimizer.zero_grad(set_to_none=True)
                accumulated_micro_batches = 0
                accumulated_tokens = 0
            if max_steps is not None and micro_batches >= max_steps:
                break

        # Apply a final incomplete accumulation group instead of discarding it.
        if accumulated_micro_batches:
            self._optimizer_update(accumulated_tokens)
            self.optimizer.zero_grad(set_to_none=True)

        if total_tokens == 0:
            raise ValueError("training loader produced no batches")
        return total_loss / total_tokens

    @torch.no_grad()
    def evaluate(self, validation_loader: Iterable[tuple[Tensor, Tensor]]) -> float:
        """Calculate token-level cross-entropy without updating model weights."""
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0

        try:
            for input_ids, target_ids in validation_loader:
                input_ids = input_ids.to(self.device, dtype=torch.long)
                target_ids = target_ids.to(self.device, dtype=torch.long)
                with self._autocast():
                    loss = self._batch_loss(input_ids, target_ids)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite validation loss")
                token_count = target_ids.numel()
                total_loss += loss.item() * token_count
                total_tokens += token_count
        finally:
            if was_training:
                self.model.train()

        if total_tokens == 0:
            raise ValueError("validation loader produced no batches")
        return total_loss / total_tokens

    def fit(
        self,
        train_loader: Iterable[tuple[Tensor, Tensor]],
        validation_loader: Iterable[tuple[Tensor, Tensor]],
        *,
        epochs: int,
        max_steps_per_epoch: int | None = None,
    ) -> list[EpochMetrics]:
        """Train for multiple epochs and evaluate on validation after each."""
        if epochs <= 0:
            raise ValueError("epochs must be positive")

        history: list[EpochMetrics] = []
        for epoch_index in range(epochs):
            train_loss = self.train_epoch(
                train_loader,
                max_steps=max_steps_per_epoch,
            )
            validation_loss = self.evaluate(validation_loader)
            history.append(
                EpochMetrics(
                    epoch=epoch_index + 1,
                    train_loss=train_loss,
                    validation_loss=validation_loss,
                )
            )
        return history


def metrics_as_dicts(history: Iterable[EpochMetrics]) -> list[dict[str, int | float]]:
    """Convert epoch metrics to plain dictionaries for JSON/CSV logging."""
    return [asdict(item) for item in history]
