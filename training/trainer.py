"""Basic autoregressive training loop and validation-loss calculation."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
import time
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
    learning_rate: float
    tokens_per_second: float
    train_duration_seconds: float
    epoch_duration_seconds: float
    peak_gpu_memory_mb: float | None


class MetricsLogger:
    """Append epoch metrics to JSON Lines and CSV files."""

    def __init__(self, jsonl_path: str | Path, csv_path: str | Path) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.csv_path = Path(csv_path)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, metrics: EpochMetrics) -> None:
        """Append one metrics record to both configured files."""
        row = asdict(metrics)
        with self.jsonl_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")

        file_exists = self.csv_path.exists() and self.csv_path.stat().st_size > 0
        with self.csv_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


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
        thermal_config: dict | None = None,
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
        self._last_learning_rate = float(self.optimizer.param_groups[0]["lr"])
        self._last_train_stats: dict[str, float | int | None] = {}
        self.global_step = 0
        self.thermal_guard = None
        if thermal_config and self.device.type == 'cuda':
            from training.thermal import ThermalGuard
            self.thermal_guard = ThermalGuard(**thermal_config)
        self.stopped_early = False
        self.best_epoch: int | None = None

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
        self._last_learning_rate = float(self.optimizer.param_groups[0]["lr"])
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
        step_succeeded = (
            not self.scaler.is_enabled() or self.scaler.get_scale() >= old_scale
        )
        if step_succeeded:
            self.global_step += 1
        if self.scheduler is not None and step_succeeded:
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
        resume_micro_batches: int = 0,
        checkpoint_callback: Callable[[int, int], None] | None = None,
    ) -> float:
        """Run optimizer updates over training batches and return mean loss."""
        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive when provided")
        if resume_micro_batches < 0:
            raise ValueError("resume_micro_batches cannot be negative")

        self.model.train()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start_time = time.perf_counter()
        total_loss = 0.0
        total_tokens = 0
        micro_batches = 0
        accumulated_micro_batches = 0
        accumulated_tokens = 0
        self.optimizer.zero_grad(set_to_none=True)

        for batch_index, (input_ids, target_ids) in enumerate(train_loader):
            if batch_index < resume_micro_batches:
                continue
            if self.thermal_guard is not None:
                self.thermal_guard.check()
            input_ids = input_ids.to(self.device, dtype=torch.long)
            target_ids = target_ids.to(self.device, dtype=torch.long)

            with self._autocast():
                loss = self._batch_loss(input_ids, target_ids)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite training loss at micro-batch {micro_batches + 1}"
                )

            token_count = int(target_ids.ne(-100).sum().item())
            if token_count == 0:
                raise ValueError("training batch contains no supervised target tokens")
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
                if checkpoint_callback is not None:
                    checkpoint_callback(
                        self.global_step,
                        resume_micro_batches + micro_batches,
                    )
            if max_steps is not None and micro_batches >= max_steps:
                break

        # Apply a final incomplete accumulation group instead of discarding it.
        if accumulated_micro_batches:
            self._optimizer_update(accumulated_tokens)
            self.optimizer.zero_grad(set_to_none=True)
            if checkpoint_callback is not None:
                checkpoint_callback(
                    self.global_step,
                    resume_micro_batches + micro_batches,
                )

        if total_tokens == 0:
            raise ValueError("training loader produced no batches")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            peak_memory_mb: float | None = (
                torch.cuda.max_memory_allocated(self.device) / (1024**2)
            )
        else:
            peak_memory_mb = None
        duration = time.perf_counter() - start_time
        self._last_train_stats = {
            "tokens": total_tokens,
            "duration_seconds": duration,
            "tokens_per_second": total_tokens / duration if duration else 0.0,
            "peak_gpu_memory_mb": peak_memory_mb,
        }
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
                if self.thermal_guard is not None:
                    self.thermal_guard.check()
                input_ids = input_ids.to(self.device, dtype=torch.long)
                target_ids = target_ids.to(self.device, dtype=torch.long)
                with self._autocast():
                    loss = self._batch_loss(input_ids, target_ids)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite validation loss")
                token_count = int(target_ids.ne(-100).sum().item())
                if token_count == 0:
                    continue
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
        logger: MetricsLogger | None = None,
        resume_micro_batches: int = 0,
        checkpoint_callback: Callable[[int, int, int], None] | None = None,
        early_stopping_patience: int | None = None,
        early_stopping_min_delta: float = 0.0,
        best_checkpoint_callback: Callable[[int, float], None] | None = None,
    ) -> list[EpochMetrics]:
        """Train for multiple epochs and evaluate on validation after each."""
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if early_stopping_patience is not None and early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive")
        if early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta must be nonnegative")

        self.stopped_early = False
        best_loss = float('inf')
        bad_epochs = 0
        history: list[EpochMetrics] = []
        for epoch_index in range(epochs):
            epoch_start = time.perf_counter()
            train_loss = self.train_epoch(
                train_loader,
                max_steps=max_steps_per_epoch,
                resume_micro_batches=resume_micro_batches if epoch_index == 0 else 0,
                checkpoint_callback=(
                    (lambda step, micro: checkpoint_callback(epoch_index + 1, step, micro))
                    if checkpoint_callback is not None
                    else None
                ),
            )
            validation_loss = self.evaluate(validation_loader)
            metrics = EpochMetrics(
                epoch=epoch_index + 1,
                train_loss=train_loss,
                validation_loss=validation_loss,
                learning_rate=self._last_learning_rate,
                tokens_per_second=float(self._last_train_stats["tokens_per_second"]),
                train_duration_seconds=float(self._last_train_stats["duration_seconds"]),
                epoch_duration_seconds=time.perf_counter() - epoch_start,
                peak_gpu_memory_mb=self._last_train_stats["peak_gpu_memory_mb"],
            )
            history.append(metrics)
            if self.thermal_guard is not None:
                print(f'Epoch {metrics.epoch}: train={train_loss:.4f} validation={validation_loss:.4f} optimizer_updates={self.global_step}', flush=True)
            if logger is not None:
                logger.log(metrics)
            if validation_loss < best_loss - early_stopping_min_delta:
                best_loss = validation_loss
                self.best_epoch = epoch_index + 1
                bad_epochs = 0
                if best_checkpoint_callback is not None:
                    best_checkpoint_callback(epoch_index + 1, validation_loss)
            else:
                bad_epochs += 1
                if early_stopping_patience is not None and bad_epochs >= early_stopping_patience:
                    self.stopped_early = True
                    break
        return history


def metrics_as_dicts(history: Iterable[EpochMetrics]) -> list[dict[str, int | float]]:
    """Convert epoch metrics to plain dictionaries for JSON/CSV logging."""
    return [asdict(item) for item in history]
