"""Benchmark full SFT, LoRA, generation settings, held-out QA, and retrieval."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import torch

from data.techqa_retrieval import TechQARetriever
from evaluation.evaluate_generation import _overlap_precision, _repeated_ngram_rate, _words
from inference.generation import generate_text
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.lora import apply_lora, load_lora_adapter


SETTINGS = [
    {"temperature": 0.0, "top_k": None, "top_p": 1.0, "repetition_penalty": 1.0},
    {"temperature": 0.7, "top_k": 40, "top_p": 0.9, "repetition_penalty": 1.1},
    {"temperature": 0.5, "top_k": 20, "top_p": 0.85, "repetition_penalty": 1.2},
    {"temperature": 0.8, "top_k": 40, "top_p": 0.95, "repetition_penalty": 1.2},
]
THRESHOLDS = [0.3, 0.45, 0.55, 0.65, 0.75, 0.9]
NEGATIVE_QUERIES = [
    "Explain quantum computing",
    "What is artificial intelligence",
    "How do I cook pasta",
    "Explain photosynthesis",
]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if line.strip():
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"expected a JSON object at {path}:{line_number}")
                records.append(record)
    if not records:
        raise ValueError(f"no records found in {path}")
    return records


def load_model(
    method: str, run_path: Path, config: GPTConfig, device: torch.device
) -> tuple[GPTModel, dict[str, Any]]:
    run = json.loads(run_path.read_text(encoding="utf-8-sig"))
    base_path = run["checkpoint"] if method == "full" else run["pretrained_checkpoint"]
    checkpoint = torch.load(base_path, map_location="cpu", weights_only=False)
    model = GPTModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    if method == "lora":
        adapter_meta = torch.load(run["checkpoint"], map_location="cpu", weights_only=False)
        apply_lora(
            model,
            rank=int(adapter_meta["rank"]),
            alpha=float(adapter_meta["alpha"]),
            dropout=float(adapter_meta.get("dropout", 0.0)),
        )
        load_lora_adapter(model, run["checkpoint"])
    return model.to(device).eval(), run


def score_generation(
    model: GPTModel,
    tokenizer: BytePairTokenizer,
    records: list[dict[str, Any]],
    setting: dict[str, Any],
    *,
    seed: int,
) -> dict[str, Any]:
    examples = []
    started = time.perf_counter()
    device = next(model.parameters()).device
    for record in records:
        generator = torch.Generator(device=device).manual_seed(seed)
        generated = generate_text(
            model,
            tokenizer,
            record["prompt"],
            max_new_tokens=48,
            generator=generator,
            **setting,
        )
        generated_words = _words(generated)
        reference_words = _words(record["response"])
        examples.append(
            {
                "id": record.get("id", ""),
                "text": generated,
                "reference": record["response"],
                "overlap_precision": _overlap_precision(generated_words, reference_words),
                "repeated_trigram_rate": _repeated_ngram_rate(generated_words),
                "exact_match": generated.strip() == record["response"].strip(),
            }
        )
    return {
        "examples": examples,
        "seconds": time.perf_counter() - started,
        "mean_overlap_precision": sum(item["overlap_precision"] for item in examples) / len(examples),
        "mean_repeated_trigram_rate": sum(item["repeated_trigram_rate"] for item in examples) / len(examples),
        "exact_match_rate": sum(item["exact_match"] for item in examples) / len(examples),
    }


def evaluate_retrieval(
    training_records: list[dict[str, Any]],
    validation_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Tune confidence on validation and measure retrieved answer overlap on test."""
    # Prepared query IDs are used only to fetch the question text, never as
    # retrieval labels: held-out source IDs cannot occur in the training catalog.
    source_questions = json.loads(Path("data/raw/techqa/train.json").read_text(encoding="utf-8-sig"))
    source_by_id = {str(item.get("id", "")): item for item in source_questions}
    training_ids = {str(item.get("id", "")) for item in training_records}
    catalog = [source_by_id[key] for key in training_ids if key in source_by_id]
    retriever = TechQARetriever(catalog)
    queries: dict[str, str] = {}
    for split_records in (validation_records, test_records):
        for record in split_records:
            identifier = str(record.get("id", ""))
            source = source_by_id.get(identifier)
            if source is None:
                raise ValueError(f"missing source question for held-out record {identifier}")
            question = str(source.get("question", "")).splitlines()[0].strip()
            queries[identifier] = question + "?"

    def score_split(records: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
        accepted = overlap_sum = repeated_negative_accepts = 0
        per_example = []
        for record in records:
            hit = retriever.search(queries[str(record["id"])], min_term_coverage=threshold)
            if hit is None:
                per_example.append({"id": record["id"], "accepted": False, "answer_overlap_precision": 0.0})
                continue
            accepted += 1
            overlap = _overlap_precision(_words(hit["answer"]), _words(record["response"]))
            overlap_sum += overlap
            per_example.append({
                "id": record["id"], "accepted": True,
                "answer_overlap_precision": overlap,
                "source_id": hit["source_id"],
                "matched_question": hit["matched_question"],
                "term_coverage": hit["term_coverage"],
                "bm25_score": hit["bm25_score"],
            })
        negative_hits = [retriever.search(query, min_term_coverage=threshold) for query in NEGATIVE_QUERIES]
        repeated_negative_accepts = sum(hit is not None for hit in negative_hits)
        return {
            "queries": len(records),
            "accepted": accepted,
            "coverage": accepted / len(records),
            "mean_answer_overlap_precision_all": overlap_sum / len(records),
            "mean_answer_overlap_precision_accepted": overlap_sum / accepted if accepted else 0.0,
            "synthetic_negative_queries": len(NEGATIVE_QUERIES),
            "synthetic_negative_false_accepts": repeated_negative_accepts,
            "examples": per_example,
        }

    validation_metrics = []
    for threshold in THRESHOLDS:
        metrics = score_split(validation_records, threshold)
        # Confidence sweep score rewards reference answer terms while charging
        # for synthetic out-of-domain false accepts. This remains a lexical proxy.
        objective = (
            metrics["mean_answer_overlap_precision_all"]
            - metrics["synthetic_negative_false_accepts"] / len(NEGATIVE_QUERIES)
        )
        validation_metrics.append(
            {
                "threshold": threshold,
                **{key: value for key, value in metrics.items() if key != "examples"},
                "selection_objective": objective,
            }
        )
    selected = max(validation_metrics, key=lambda item: (item["selection_objective"], -item["threshold"]))
    threshold = selected["threshold"]
    return {
        "catalog": "training split only",
        "catalog_questions": len(retriever.records),
        "validation": {
            "threshold_sweep": validation_metrics,
            "selected_threshold": threshold,
            "selection_rule": "maximize mean reference answer overlap precision minus synthetic negative false-accept rate; tie-break lower threshold for coverage",
            "synthetic_negative_queries": NEGATIVE_QUERIES,
        },
        "test": {"threshold": threshold, **score_split(test_records, threshold)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="evaluation/results/technical_quality")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-examples", type=int, default=60)
    parser.add_argument("--test-examples", type=int, default=None)
    args = parser.parse_args()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    tokenizer = BytePairTokenizer.load("tokenizer/tokenizer.json")
    config = GPTConfig.from_yaml("configs/medium.yaml")
    training = read_jsonl("data/processed/techqa/train.jsonl")
    validation = read_jsonl("data/processed/techqa/validation.jsonl")
    test = read_jsonl("data/processed/techqa/test.jsonl")
    if args.validation_examples < 1:
        parser.error("--validation-examples must be positive")
    if args.test_examples is not None:
        if args.test_examples < 1:
            parser.error("--test-examples must be positive")
        test = test[: args.test_examples]
    if args.validation_examples < len(validation):
        validation = validation[: args.validation_examples]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    method_results = {}
    generation_rows = []
    for method in ("full", "lora"):
        model, run = load_model(method, Path(f"experiments/quality_{method}/run.json"), config, device)
        scored_settings = []
        for setting in SETTINGS:
            metrics = score_generation(model, tokenizer, validation, setting, seed=args.seed)
            row = {"method": method, "split": "validation", "settings": setting, **metrics}
            scored_settings.append(row)
            generation_rows.append(row)
        best = max(
            scored_settings,
            key=lambda row: (
                row["mean_overlap_precision"] - row["mean_repeated_trigram_rate"],
                -row["mean_repeated_trigram_rate"],
            ),
        )
        test_metrics = score_generation(model, tokenizer, test, best["settings"], seed=args.seed)
        test_row = {"method": method, "split": "test", "settings": best["settings"], **test_metrics}
        generation_rows.append(test_row)
        method_results[method] = {
            "run_id": run.get("experiment_id"),
            "fine_tuning_method": run.get("fine_tuning_method"),
            "training_examples": run.get("training_examples"),
            "validation_examples": run.get("validation_examples"),
            "parameter_counts": run.get("parameter_counts"),
            "validation_selected_settings": best["settings"],
            "validation_setting_results": [
                {key: row[key] for key in ("settings", "mean_overlap_precision", "mean_repeated_trigram_rate", "exact_match_rate", "seconds")}
                for row in scored_settings
            ],
            "test_result": {key: value for key, value in test_row.items() if key not in ("method", "split")},
            "checkpoint": run.get("checkpoint"),
            "base_checkpoint": run.get("pretrained_checkpoint"),
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    retrieval = evaluate_retrieval(training, validation, test)
    report = {
        "seed": args.seed,
        "device": str(device),
        "model": config.name,
        "data": {
            "training_examples": len(training),
            "validation_examples": len(validation),
            "test_examples": len(test),
            "test_split_used_for_setting_selection": False,
        },
        "method_notes": {
            "generation_selection": "best validation overlap precision minus repeated-trigram rate; test evaluated once with selected settings",
            "generation_metrics": "lexical overlap and repetition are proxies, not semantic correctness judgments",
            "retrieval": "training split catalog only; threshold selected on validation; held-out test includes four synthetic out-of-domain negatives",
        },
        "fine_tuning_comparison": method_results,
        "generation": generation_rows,
        "retrieval": retrieval,
    }
    (output_dir / "benchmark.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    generation_csv = []
    for row in generation_rows:
        generation_csv.append({
            "method": row["method"],
            "split": row["split"],
            "temperature": row["settings"]["temperature"],
            "top_k": row["settings"]["top_k"],
            "top_p": row["settings"]["top_p"],
            "repetition_penalty": row["settings"]["repetition_penalty"],
            "examples": len(row["examples"]),
            "seconds": row["seconds"],
            "mean_overlap_precision": row["mean_overlap_precision"],
            "mean_repeated_trigram_rate": row["mean_repeated_trigram_rate"],
            "exact_match_rate": row["exact_match_rate"],
        })
    with (output_dir / "generation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(generation_csv[0]))
        writer.writeheader()
        writer.writerows(generation_csv)
    retrieval_rows = retrieval["validation"]["threshold_sweep"]
    with (output_dir / "retrieval_thresholds.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "threshold", "accepted", "queries", "coverage",
            "mean_answer_overlap_precision_all", "mean_answer_overlap_precision_accepted",
            "synthetic_negative_queries", "synthetic_negative_false_accepts", "selection_objective",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(retrieval_rows)

    lines = [
        "# Technical Quality Benchmark",
        "",
        "Seed: 42. Test data was held out from decoding-setting and retrieval-threshold selection.",
        f"Device: {device}. Dataset sizes: {len(training)} train, {len(validation)} validation, {len(test)} test.",
        "",
        "## Full fine-tuning vs LoRA",
        "",
        "| Method | Trainable parameters | Validation loss | Best validation settings | Test overlap precision | Test repeated trigram rate | Test exact match |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for method, result in method_results.items():
        counts = result["parameter_counts"] or {}
        run_json = json.loads(Path(f"experiments/quality_{method}/run.json").read_text(encoding="utf-8-sig"))
        last_metric = run_json.get("metrics", [{}])[-1]
        test_result = result["test_result"]
        lines.append(
            f"| {method} | {counts.get('trainable_parameters')} | {last_metric.get('validation_loss', 0):.4f} | "
            f"`{json.dumps(result['validation_selected_settings'], separators=(',', ':'))}` | "
            f"{test_result['mean_overlap_precision']:.4f} | {test_result['mean_repeated_trigram_rate']:.4f} | "
            f"{test_result['exact_match_rate']:.4f} |"
        )
    lines += [
        "",
        "Overlap and repetition are automatic lexical proxies; exact match is very strict for open answers. Read the JSON per-example generations before treating these as answer-quality judgments.",
        "",
        "## Decoding settings",
        "",
        "Each method selected one setting on the validation split using overlap precision minus repeated-trigram rate. That setting was then evaluated once on test data.",
        "",
        "| Method | Split | Temperature | Top-k | Top-p | Repetition penalty | Examples | Overlap precision | Repeated trigram rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in generation_csv:
        lines.append(
            f"| {row['method']} | {row['split']} | {row['temperature']} | {row['top_k']} | {row['top_p']} | "
            f"{row['repetition_penalty']} | {row['examples']} | {row['mean_overlap_precision']:.4f} | "
            f"{row['mean_repeated_trigram_rate']:.4f} |"
        )
    test_retrieval = retrieval["test"]
    lines += [
        "",
        "## Retrieval confidence",
        "",
        f"Validation selected minimum term coverage {retrieval['validation']['selected_threshold']:.2f}. On held-out TechQA positives, retrieval coverage was {test_retrieval['coverage']:.4f} ({test_retrieval['accepted']}/{test_retrieval['queries']}); mean retrieved answer overlap precision was {test_retrieval['mean_answer_overlap_precision_all']:.4f} across all queries and {test_retrieval['mean_answer_overlap_precision_accepted']:.4f} among accepted queries. Synthetic negative false accepts: {test_retrieval['synthetic_negative_false_accepts']}/{test_retrieval['synthetic_negative_queries']}.",
        "",
        "The retrieval catalog contains only the TechQA training questions. Held-out queries use their original question wording. Retrieved answer overlap is a lexical proxy against the held-out reference, not a semantic correctness judgment. Four synthetic negatives are a small diagnostic, not a representative OOD test set. The retriever's term coverage is not a calibrated probability.",
        "",
        "Detailed per-example generations, validation sweep, checkpoint references, and counts are in `benchmark.json`; tabular data are in `generation.csv` and `retrieval_thresholds.csv`.",
        "",
    ]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "device": str(device), "retrieval_test": test_retrieval}, indent=2))


if __name__ == "__main__":
    main()
