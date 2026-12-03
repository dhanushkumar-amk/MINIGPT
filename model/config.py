"""Model configuration loading and GPT parameter-count estimates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class GPTConfig:
    """Configuration for a decoder-only GPT model."""

    name: str
    vocab_size: int
    context_length: int
    hidden_size: int
    num_layers: int
    num_heads: int
    intermediate_size: int
    dropout: float = 0.1
    bias: bool = True
    tie_embeddings: bool = True
    activation: str = "gelu"
    normalization: str = "layernorm"
    positional_encoding: str = "learned"
    feedforward_type: str = "mlp"
    attention_backend: str = "manual"
    num_kv_heads: int | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "vocab_size",
            "context_length",
            "hidden_size",
            "num_layers",
            "num_heads",
            "intermediate_size",
        ):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        if self.num_kv_heads is not None and (self.num_kv_heads <= 0 or self.num_heads % self.num_kv_heads):
            raise ValueError("num_kv_heads must be positive and divide num_heads")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")
        if self.positional_encoding.lower() not in {"learned", "rope"}:
            raise ValueError("positional_encoding must be 'learned' or 'rope'")
        if self.positional_encoding.lower() == "rope" and (self.hidden_size // self.num_heads) % 2:
            raise ValueError("RoPE requires an even attention head size")
        if self.normalization.lower() not in {"layernorm", "rmsnorm"}:
            raise ValueError("normalization must be 'layernorm' or 'rmsnorm'")
        if self.feedforward_type.lower() not in {"mlp", "swiglu"}:
            raise ValueError("feedforward_type must be 'mlp' or 'swiglu'")
        if self.attention_backend.lower() not in {"manual", "sdpa"}:
            raise ValueError("attention_backend must be 'manual' or 'sdpa'")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "GPTConfig":
        """Build a config from the contents of a YAML ``model`` mapping."""
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(
                f"unknown model configuration keys: {', '.join(sorted(unknown))}"
            )
        try:
            return cls(**values)
        except TypeError as error:
            raise ValueError(f"invalid model configuration: {error}") from error

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GPTConfig":
        """Load a YAML file with a top-level ``model`` section."""
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8-sig") as stream:
            payload = yaml.safe_load(stream)
        if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
            raise ValueError(f"{config_path} must contain a top-level 'model' mapping")
        return cls.from_dict(payload["model"])

    def parameter_breakdown(self) -> dict[str, int]:
        """Count parameters by component under the project's GPT assumptions."""
        d = self.hidden_size
        intermediate = self.intermediate_size
        layers = self.num_layers

        kv_width = (self.num_kv_heads or self.num_heads) * (d // self.num_heads)
        attention_per_layer = 2 * d * d + 2 * d * kv_width
        if self.feedforward_type.lower() == "swiglu":
            feedforward_per_layer = 3 * d * intermediate
            if self.bias:
                feedforward_per_layer += 2 * intermediate + d
        else:
            feedforward_per_layer = 2 * d * intermediate
            if self.bias:
                feedforward_per_layer += intermediate + d
        normalization_per_layer = (
            2 * d if self.normalization.lower() == "rmsnorm" else (4 if self.bias else 2) * d
        )
        if self.bias:
            attention_per_layer += 2 * d + 2 * kv_width

        output_head = 0 if self.tie_embeddings else self.vocab_size * d
        if not self.tie_embeddings and self.bias:
            output_head += self.vocab_size

        breakdown = {
            "token_embeddings": self.vocab_size * d,
            "position_embeddings": (
                self.context_length * d if self.positional_encoding.lower() == "learned" else 0
            ),
            "attention": layers * attention_per_layer,
            "feedforward": layers * feedforward_per_layer,
            "block_normalization": layers * normalization_per_layer,
            "final_normalization": (
                d if self.normalization.lower() == "rmsnorm" else (2 if self.bias else 1) * d
            ),
            "output_head": output_head,
        }
        breakdown["total"] = sum(breakdown.values())
        return breakdown

    @property
    def parameter_count(self) -> int:
        """Total number of parameters implied by this configuration."""
        return self.parameter_breakdown()["total"]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation."""
        return asdict(self)

    def matches_saved_dict(self, values: dict[str, Any]) -> bool:
        """Compare configs while defaulting fields absent in older checkpoints."""
        try:
            return GPTConfig.from_dict(values).to_dict() == self.to_dict()
        except (TypeError, ValueError):
            return False
