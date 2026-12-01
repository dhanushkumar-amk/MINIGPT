"""Calculate next-token loss and perplexity on saved text splits."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from data.dataset import load_hf_split
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer


def _load_checkpoint(path: str | Path, config: GPTConfig) -> dict[str, Any]:
    try:
        checkpoint: dict[str, Any] = torch.load(
            path, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    saved_config = checkpoint.get("model_config")
    if saved_config is not None and not config.matches_saved_dict(saved_config):
        raise ValueError(f"model config does not match checkpoint {path}")
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"checkpoint {path} does not contain model_state_dict")
    return checkpoint


def _document_indices(count: int, *, max_documents: int | None, seed: int) -> list[int]:
    indices = list(range(count))
    if max_documents is not None and max_documents < count:
        random.Random(seed).shuffle(indices)
        indices = indices[:max_documents]
    return indices


@torch.inference_mode()
def evaluate_split(
    model: GPTModel,
    documents: Any,
    tokenizer: BytePairTokenizer,
    *,
    text_field: str,
    batch_size: int,
    max_documents: int | None,
    seed: int,
    device: torch.device,
) -> dict[str, int | float]:
    """Stream a split and aggregate cross-entropy over every scored token."""
    indices = _document_indices(len(documents), max_documents=max_documents, seed=seed)
    pending_inputs: list[list[int]] = []
    pending_targets: list[list[int]] = []
    total_loss = 0.0
    total_tokens = 0
    context_length = model.config.context_length
    pad_id = tokenizer.special_to_id["<pad>"]

    def score_pending() -> None:
        nonlocal total_loss, total_tokens, pending_inputs, pending_targets
        if not pending_inputs:
            return
        sequence_length = max(map(len, pending_inputs))
        input_batch = torch.full(
            (len(pending_inputs), sequence_length), pad_id, dtype=torch.long, device=device
        )
        target_batch = torch.full(
            (len(pending_targets), sequence_length), -100, dtype=torch.long, device=device
        )
        for row, (inputs, targets) in enumerate(zip(pending_inputs, pending_targets)):
            input_batch[row, : len(inputs)] = torch.tensor(inputs, device=device)
            target_batch[row, : len(targets)] = torch.tensor(targets, device=device)
        logits = model(input_batch)
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            target_batch.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_loss += float(loss_sum.item())
        total_tokens += int(target_batch.ne(-100).sum().item())
        pending_inputs = []
        pending_targets = []

    for index in indices:
        document = documents[index][text_field]
        if not isinstance(document, str):
            raise ValueError(f"expected string in dataset field {text_field!r}")
        token_ids = tokenizer.encode(document, add_bos=True, add_eos=True)
        for start in range(0, max(0, len(token_ids) - 1), context_length):
            input_ids = token_ids[start : start + context_length]
            target_ids = token_ids[start + 1 : start + context_length + 1]
            if not input_ids or not target_ids:
                continue
            pending_inputs.append(input_ids)
            pending_targets.append(target_ids)
            if len(pending_inputs) >= batch_size:
                score_pending()
    score_pending()
    if total_tokens == 0:
        raise ValueError("evaluation split produced no next-token targets")
    loss = total_loss / total_tokens
    try:
        perplexity = math.exp(loss)
    except OverflowError:
        perplexity = None
    return {
        "documents_available": len(documents),
        "documents_evaluated": len(indices),
        "tokens_evaluated": total_tokens,
        "loss": loss,
        "perplexity": perplexity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Saved Hugging Face DatasetDict")
    parser.add_argument("tokenizer", help="Saved BPE tokenizer JSON")
    parser.add_argument("checkpoint", help="Model checkpoint")
    parser.add_argument("output", help="Output JSON report path")
    parser.add_argument("--model-config", default="configs/medium.yaml")
    parser.add_argument("--splits", nargs="+", choices=("validation", "test"), default=("validation", "test"))
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-documents", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.max_documents is not None and args.max_documents <= 0):
        parser.error("batch size and max documents must be positive")

    config = GPTConfig.from_yaml(args.model_config)
    tokenizer = BytePairTokenizer.load(args.tokenizer)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("tokenizer vocabulary size does not match model configuration")
    checkpoint = _load_checkpoint(args.checkpoint, config)
    model = GPTModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model.to(device).eval()

    results: dict[str, dict[str, int | float]] = {}
    for split in args.splits:
        split_dataset = load_hf_split(args.dataset, split)
        results[split] = evaluate_split(
            model,
            split_dataset,
            tokenizer,
            text_field=args.text_field,
            batch_size=args.batch_size,
            max_documents=args.max_documents,
            seed=args.seed,
            device=device,
        )
    report = {
        "model": config.name,
        "model_config_path": args.model_config,
        "model_config": config.to_dict(),
        "checkpoint": str(args.checkpoint),
        "tokenizer": str(args.tokenizer),
        "dataset": str(args.dataset),
        "device": str(device),
        "seed": args.seed,
        "max_documents_per_split": args.max_documents,
        "batch_size": args.batch_size,
        "context_length": config.context_length,
        "evaluation_settings": {
            "metric": "token_weighted_next_token_cross_entropy_and_perplexity",
            "splits": args.splits,
            "text_field": args.text_field,
            "sampling": "seeded random document sample" if args.max_documents else "full split",
        },
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        fields = [
            "split", "documents_available", "documents_evaluated",
            "tokens_evaluated", "loss", "perplexity",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for split, metrics in results.items():
            writer.writerow({"split": split, **metrics})
    print(json.dumps(report, indent=2))
    print(f"Saved JSON report to {output}")
    print(f"Saved CSV results to {csv_path}")


if __name__ == "__main__":
    main()
