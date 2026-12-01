"""Compare KV-cache, precision, and full-SFT versus LoRA experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
import yaml


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _last_metrics(run: dict[str, Any]) -> dict[str, Any]:
    metrics = run.get("metrics", [])
    if not metrics:
        raise ValueError("run metadata does not contain epoch metrics")
    return metrics[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("performance_report", help="Combined training/inference benchmark JSON")
    parser.add_argument("full_sft_run", help="Full fine-tuning run.json")
    parser.add_argument("lora_run", help="LoRA fine-tuning run.json")
    parser.add_argument("output", help="Output JSON report path; sibling CSV is also written")
    parser.add_argument("--sft-config", default="configs/sft.yaml")
    parser.add_argument("--lora-config", default="configs/lora.yaml")
    args = parser.parse_args()

    performance = _read_json(args.performance_report)
    full_sft = _read_json(args.full_sft_run)
    lora = _read_json(args.lora_run)
    with Path(args.sft_config).open("r", encoding="utf-8-sig") as stream:
        sft_settings = yaml.safe_load(stream)["sft"]
    with Path(args.lora_config).open("r", encoding="utf-8-sig") as stream:
        lora_settings = yaml.safe_load(stream)["lora"]
    inference_results = performance["inference"]["results"]
    by_cache = {item["use_kv_cache"]: item for item in inference_results}
    uncached = by_cache[False]
    cached = by_cache[True]
    full_metrics = _last_metrics(full_sft)
    lora_metrics = _last_metrics(lora)

    lora_parameters = lora.get("parameter_counts", {})
    lora_trainable = int(lora_parameters.get("trainable_parameters", 0))
    lora_total = int(lora_parameters.get("total_parameters", 0))
    if not lora_trainable or not lora_total:
        raise ValueError("LoRA run metadata is missing parameter counts")
    full_trainable = lora_total - lora_trainable
    if full_trainable <= 0:
        raise ValueError("LoRA counts do not contain a valid frozen base model size")
    reduction = 1.0 - lora_trainable / full_trainable
    cuda_available = torch.cuda.is_available()

    comparisons = [
        {
            "category": "kv_cache",
            "variant": "disabled",
            "status": "measured",
            "latency_seconds_median": uncached["latency_seconds"]["median"],
            "tokens_per_second": uncached["tokens_per_second"],
            "trainable_parameters": None,
            "validation_loss": None,
            "notes": "Greedy 32-token MiniGPT-M generation on the benchmark prompt.",
        },
        {
            "category": "kv_cache",
            "variant": "enabled",
            "status": "measured",
            "latency_seconds_median": cached["latency_seconds"]["median"],
            "tokens_per_second": cached["tokens_per_second"],
            "trainable_parameters": None,
            "validation_loss": None,
            "notes": "Same prompt/checkpoint/settings as cache-disabled result.",
        },
        {
            "category": "precision",
            "variant": "fp32",
            "status": "measured",
            "latency_seconds_median": None,
            "tokens_per_second": performance["training"]["tokens_per_second"],
            "trainable_parameters": None,
            "validation_loss": None,
            "notes": "Training throughput measured in FP32; inference run uses FP32 model weights.",
        },
        {
            "category": "precision",
            "variant": "fp16",
            "status": "unavailable",
            "latency_seconds_median": None,
            "tokens_per_second": None,
            "trainable_parameters": None,
            "validation_loss": None,
            "notes": (
                "This environment has CPU-only PyTorch and no CUDA device; FP16 training/inference "
                "was not measured. Run the benchmark on CUDA to compare precision modes."
            ),
        },
        {
            "category": "fine_tuning",
            "variant": "full_sft",
            "status": "measured",
            "duration_seconds": full_metrics.get("train_duration_seconds"),
            "tokens_per_second": full_metrics.get("tokens_per_second"),
            "trainable_parameters": full_trainable,
            "validation_loss": full_metrics.get("validation_loss"),
            "notes": "Final epoch from the seeded three-epoch SFT run (4 train, 1 validation examples).",
        },
        {
            "category": "fine_tuning",
            "variant": "lora_rank_8",
            "status": "measured",
            "duration_seconds": lora_metrics.get("train_duration_seconds"),
            "tokens_per_second": lora_metrics.get("tokens_per_second"),
            "trainable_parameters": lora_trainable,
            "validation_loss": lora_metrics.get("validation_loss"),
            "notes": "Final epoch; adapters target attention QKV/output projections.",
        },
    ]
    report = {
        "model": performance["model"],
        "model_config": performance["model_config"],
        "device": performance["device"],
        "cuda_available": cuda_available,
        "sources": {
            "performance_report": args.performance_report,
            "full_sft_run": args.full_sft_run,
            "lora_run": args.lora_run,
        },
        "fine_tuning_settings": {
            "sft_config_path": args.sft_config,
            "shared_sft": sft_settings,
            "lora_config_path": args.lora_config,
            "lora": lora_settings,
            "training_examples": full_sft.get("training_examples"),
            "validation_examples": full_sft.get("validation_examples"),
            "seed": full_sft.get("seed"),
            "epochs": len(full_sft.get("metrics", [])),
        },
        "comparisons": {
            "kv_cache_throughput_change_fraction": (
                cached["tokens_per_second"] / uncached["tokens_per_second"] - 1.0
            ),
            "lora_trainable_parameter_reduction_fraction": reduction,
            "full_sft_validation_loss": full_metrics.get("validation_loss"),
            "lora_validation_loss": lora_metrics.get("validation_loss"),
            "lora_total_parameters_including_adapters": lora_total,
            "full_sft_trainable_parameters": full_trainable,
            "lora_trainable_parameters": lora_trainable,
        },
        "precision_note": (
            "FP16 unavailable because CUDA is not available in this environment."
            if not cuda_available
            else "FP16 status reflects the supplied performance benchmark."
        ),
        "results": comparisons,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    fields = [
        "category", "variant", "status", "latency_seconds_median", "duration_seconds", "tokens_per_second",
        "trainable_parameters", "validation_loss", "notes",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparisons)
    print(json.dumps({"comparisons": report["comparisons"], "precision_note": report["precision_note"]}, indent=2))
    print(f"Saved JSON report to {output}")
    print(f"Saved CSV results to {csv_path}")


if __name__ == "__main__":
    main()
