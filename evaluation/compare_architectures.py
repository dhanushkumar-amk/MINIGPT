"""Run one-component-at-a-time architecture experiments from a common baseline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml
from datasets import load_from_disk

from model import GPTConfig
from training.experiment_tracking import create_experiment_id


VARIANTS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "rope": {"positional_encoding": "rope"},
    "rmsnorm": {"normalization": "rmsnorm"},
    "swiglu": {"feedforward_type": "swiglu"},
    "sdpa": {"attention_backend": "sdpa"},
    "gqa": {"num_kv_heads": 2},
    "modern": {"positional_encoding": "rope", "normalization": "rmsnorm",
               "feedforward_type": "swiglu", "attention_backend": "sdpa",
               "num_kv_heads": 2, "intermediate_size": 384},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Prepared saved DatasetDict")
    parser.add_argument("tokenizer", help="Saved BPE tokenizer JSON")
    parser.add_argument("output", help="Comparison JSON path; sibling CSV is written")
    parser.add_argument("--base-config", default="configs/debug.yaml")
    parser.add_argument("--training-config", default="configs/architecture_experiment_training.yaml")
    parser.add_argument("--output-dir", default="experiments/architecture_comparison")
    parser.add_argument("--train-documents", type=int, default=128)
    parser.add_argument("--validation-documents", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.train_documents, args.validation_documents, args.max_steps) <= 0:
        parser.error("document counts and max-steps must be positive")

    base_config = GPTConfig.from_yaml(args.base_config)
    with Path(args.training_config).open("r", encoding="utf-8-sig") as stream:
        training_settings = yaml.safe_load(stream)["training"]
    saved_dataset = load_from_disk(args.dataset)
    train_split = saved_dataset["train"]
    validation_split = saved_dataset["validation"]

    def sample_fingerprints(split, sample_seed: int, requested: int) -> tuple[str, str]:
        selected_count = min(len(split), requested)
        indices = random.Random(sample_seed).sample(range(len(split)), selected_count)
        index_hash = hashlib.sha256(
            json.dumps(indices, separators=(",", ":")).encode()
        ).hexdigest()
        selected_texts = list(split.select(indices)["text"])
        text_hash = hashlib.sha256(
            json.dumps(selected_texts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return index_hash, text_hash

    train_index_hash, train_text_hash = sample_fingerprints(
        train_split, args.seed, args.train_documents
    )
    validation_index_hash, validation_text_hash = sample_fingerprints(
        validation_split, args.seed + 1, args.validation_documents
    )
    tokenizer_sha256 = hashlib.sha256(Path(args.tokenizer).read_bytes()).hexdigest()
    training_batch_size = int(training_settings.get("micro_batch_size", 2))
    token_budget = args.max_steps * training_batch_size * base_config.context_length
    expected_optimizer_updates = math.ceil(
        args.max_steps / int(training_settings.get("gradient_accumulation_steps", 1))
    )
    experiment_id = create_experiment_id()
    output_dir = Path(args.output_dir) / experiment_id
    output_dir.mkdir(parents=True, exist_ok=True)
    experiment_results: list[dict[str, Any]] = []

    for variant, changes in VARIANTS.items():
        config_values = base_config.to_dict()
        config_values.update(changes)
        changed_keys = {
            key for key, value in config_values.items() if value != base_config.to_dict()[key]
        }
        if changed_keys != set(changes):
            raise ValueError(f"{variant} changes unexpected model fields: {sorted(changed_keys)}")
        config_path = output_dir / "configs" / f"{variant}.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            yaml.safe_dump({"model": config_values}, sort_keys=False),
            encoding="utf-8",
        )
        run_dir = output_dir / variant
        command = [
            sys.executable,
            "-m",
            "training.pretrain",
            args.dataset,
            args.tokenizer,
            "--model-config",
            str(config_path),
            "--training-config",
            args.training_config,
            "--output-dir",
            str(run_dir),
            "--train-documents",
            str(args.train_documents),
            "--validation-documents",
            str(args.validation_documents),
            "--max-steps",
            str(args.max_steps),
            "--seed",
            str(args.seed),
        ]
        subprocess.run(command, check=True)
        run_info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        if run_info["train_documents"] != min(len(train_split), args.train_documents):
            raise ValueError(f"{variant} did not use the requested training documents")
        if run_info["validation_documents"] != min(len(validation_split), args.validation_documents):
            raise ValueError(f"{variant} did not use the requested validation documents")
        if run_info["training_micro_batches"] != args.max_steps:
            raise ValueError(f"{variant} did not complete the shared micro-batch budget")
        if run_info["optimizer_updates"] != expected_optimizer_updates:
            raise ValueError(f"{variant} did not complete the shared optimizer-update budget")
        metrics = run_info["metrics"][-1]
        experiment_results.append(
            {
                "variant": variant,
                "experiment_id": run_info["experiment_id"],
                "changed_fields": changes,
                "model_config": config_values,
                "config_path": str(config_path),
                "run_directory": str(run_dir),
                "parameters": run_info["parameters"],
                "train_documents": run_info["train_documents"],
                "validation_documents": run_info["validation_documents"],
                "micro_batches": run_info["training_micro_batches"],
                "optimizer_updates": run_info["optimizer_updates"],
                "training_token_budget": token_budget,
                "train_sample_indices_sha256": train_index_hash,
                "train_sample_text_sha256": train_text_hash,
                "validation_sample_indices_sha256": validation_index_hash,
                "validation_sample_text_sha256": validation_text_hash,
                "metrics": metrics,
            }
        )

    baseline_validation_loss = experiment_results[0]["metrics"]["validation_loss"]
    for result in experiment_results:
        result["validation_loss_delta_from_baseline"] = (
            result["metrics"]["validation_loss"] - baseline_validation_loss
        )
    report = {
        "experiment_id": experiment_id,
        "output_dir": str(output_dir),
        "dataset": args.dataset,
        "tokenizer": args.tokenizer,
        "tokenizer_sha256": tokenizer_sha256,
        "base_config_path": args.base_config,
        "training_config_path": args.training_config,
        "training_settings": training_settings,
        "seed": args.seed,
        "train_documents_requested": args.train_documents,
        "validation_documents_requested": args.validation_documents,
        "max_micro_batches": args.max_steps,
        "training_token_budget_per_variant": token_budget,
        "train_sample_indices_sha256": train_index_hash,
        "train_sample_text_sha256": train_text_hash,
        "validation_sample_indices_sha256": validation_index_hash,
        "validation_sample_text_sha256": validation_text_hash,
        "data_sampling": {
            "train_split_documents": len(train_split),
            "validation_split_documents": len(validation_split),
            "training_indices": "random.Random(seed).sample(range(split_size), train_documents)",
            "validation_indices": "random.Random(seed + 1).sample(range(split_size), validation_documents)",
            "shuffle": "fixed deterministic index sample for every variant",
        },
        "design": "Component ablations and a combined modern variant share data, context, tokenizer, micro-batches and optimizer updates. Parameter counts are reported; modern feed-forward width is adjusted for a similar parameter budget.",
        "note": "Short debug runs compare execution and recorded metrics; they are not converged quality experiments.",
        "experiments": experiment_results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    fields = [
        "experiment_id", "variant", "changed_fields", "parameters", "train_documents", "validation_documents",
        "micro_batches", "optimizer_updates", "train_loss", "validation_loss",
        "training_token_budget", "validation_loss_delta_from_baseline", "tokens_per_second",
        "train_duration_seconds", "peak_gpu_memory_mb", "training_token_budget",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in experiment_results:
            metrics = item["metrics"]
            writer.writerow(
                {
                    "variant": item["variant"],
                    "experiment_id": item["experiment_id"],
                    "changed_fields": json.dumps(item["changed_fields"], sort_keys=True),
                    "parameters": item["parameters"],
                    "train_documents": item["train_documents"],
                    "validation_documents": item["validation_documents"],
                    "micro_batches": item["micro_batches"],
                    "optimizer_updates": item["optimizer_updates"],
                    "training_token_budget": item["training_token_budget"],
                    "train_loss": metrics["train_loss"],
                    "validation_loss": metrics["validation_loss"],
                    "validation_loss_delta_from_baseline": item["validation_loss_delta_from_baseline"],
                    "tokens_per_second": metrics["tokens_per_second"],
                    "train_duration_seconds": metrics["train_duration_seconds"],
                    "peak_gpu_memory_mb": metrics["peak_gpu_memory_mb"],
                    "training_token_budget": item["training_token_budget"],
                }
            )
    print(json.dumps({"output": str(output), "csv": str(csv_path), "experiments": experiment_results}, indent=2))


if __name__ == "__main__":
    main()
