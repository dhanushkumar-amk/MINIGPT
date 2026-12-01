"""Utilities for persistent, comparable MiniGPT training-run records."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


def create_experiment_id() -> str:
    """Return a sortable UTC timestamp plus a random uniqueness suffix."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid4().hex[:10]}"


def write_experiment_record(
    output_dir: str | Path,
    *,
    run_info: dict[str, Any],
    model_config: dict[str, Any],
    training_config: dict[str, Any],
    dataset_config: dict[str, Any],
) -> Path:
    """Write a run manifest and separate snapshots of its configs."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    snapshots = {
        "model_config.json": model_config,
        "training_config.json": training_config,
        "dataset_config.json": dataset_config,
        "run.json": run_info,
    }
    for filename, payload in snapshots.items():
        (destination / filename).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
    return destination / "run.json"
