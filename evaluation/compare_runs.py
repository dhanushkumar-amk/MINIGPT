"""Compare saved MiniGPT training-run manifests side by side."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def _read_run(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    run = json.loads(source.read_text(encoding="utf-8-sig"))

    def config_snapshot(name: str) -> Any:
        inline = run.get(name)
        snapshot = source.parent / f"{name}.json"
        if inline is not None:
            return inline
        if snapshot.exists():
            return json.loads(snapshot.read_text(encoding="utf-8-sig"))
        return None

    metrics = run.get("metrics", [])
    last = metrics[-1] if metrics else {}
    parameters = run.get("parameters")
    if parameters is None:
        parameters = run.get("parameter_counts", {}).get("total_parameters")
    experiment_id = run.get("experiment_id")
    if not experiment_id:
        digest = hashlib.sha256(str(source.resolve()).encode("utf-8")).hexdigest()[:12]
        experiment_id = f"legacy-{digest}"
    return {
        "experiment_id": experiment_id,
        "run_type": run.get("run_type", run.get("stage", "legacy")),
        "run_path": str(source),
        "output_dir": run.get("output_dir", str(source.parent)),
        "model": run.get("model"),
        "fine_tuning_method": run.get("fine_tuning_method"),
        "seed": run.get("seed"),
        "parameters": parameters,
        "training_loss": last.get("train_loss"),
        "validation_loss": last.get("validation_loss"),
        "learning_rate": last.get("learning_rate"),
        "tokens_per_second": last.get("tokens_per_second"),
        "train_duration_seconds": last.get("train_duration_seconds"),
        "peak_gpu_memory_mb": last.get("peak_gpu_memory_mb"),
        "checkpoint": run.get("checkpoint"),
        "sample_generation": run.get("sample_generation"),
        "model_config": config_snapshot("model_config"),
        "training_config": config_snapshot("training_config"),
        "dataset_config": config_snapshot("dataset_config"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Paths to run.json manifests")
    parser.add_argument("output", help="Output JSON path; sibling CSV is also written")
    args = parser.parse_args()
    entries = [_read_run(path) for path in args.runs]
    ids = [entry["experiment_id"] for entry in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("run manifests contain duplicate experiment IDs")
    report = {
        "runs_compared": len(entries),
        "runs": entries,
        "note": "Legacy manifests without an ID receive a stable path-derived legacy ID for comparison.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    fields = [
        "experiment_id", "run_type", "run_path", "model", "fine_tuning_method", "seed",
        "parameters", "training_loss", "validation_loss", "learning_rate", "tokens_per_second",
        "train_duration_seconds", "peak_gpu_memory_mb", "checkpoint", "sample_generation",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in entries)
    print(json.dumps({"runs_compared": len(entries), "output": str(output), "csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()
