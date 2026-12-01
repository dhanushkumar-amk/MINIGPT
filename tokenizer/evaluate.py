"""Measure tokenizer efficiency on saved train/validation/test splits."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from datasets import DatasetDict, load_from_disk

from tokenizer.bpe import BytePairTokenizer


def _sample_texts(dataset: Any, *, limit: int, seed: int) -> list[str]:
    count = min(len(dataset), limit)
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    return dataset.select(indices[:count])["text"]


def evaluate_split(
    tokenizer: BytePairTokenizer,
    texts: list[str],
) -> dict[str, int | float | bool]:
    """Calculate compression, exact round-trip, and throughput metrics."""
    # Warm up before the timed pass so the first-call overhead does not dominate.
    warmup = texts[: min(50, len(texts))]
    for text in warmup:
        tokenizer.encode(text)

    start = time.perf_counter()
    encoded = [tokenizer.encode(text) for text in texts]
    encode_seconds = time.perf_counter() - start

    total_chars = sum(len(text) for text in texts)
    total_utf8_bytes = sum(len(text.encode("utf-8")) for text in texts)
    total_tokens = sum(map(len, encoded))

    start = time.perf_counter()
    decoded = [tokenizer.decode(ids) for ids in encoded]
    decode_seconds = time.perf_counter() - start
    exact_round_trip_documents = sum(original == restored for original, restored in zip(texts, decoded))

    return {
        "documents_measured": len(texts),
        "characters": total_chars,
        "utf8_bytes": total_utf8_bytes,
        "tokens": total_tokens,
        "tokens_per_document": total_tokens / len(texts) if texts else 0.0,
        "characters_per_token": total_chars / total_tokens if total_tokens else 0.0,
        "utf8_bytes_per_token": total_utf8_bytes / total_tokens if total_tokens else 0.0,
        "token_to_character_ratio": total_tokens / total_chars if total_chars else 0.0,
        "exact_round_trip_documents": exact_round_trip_documents,
        "round_trip_accuracy": exact_round_trip_documents / len(texts) if texts else 0.0,
        "encoding_seconds": encode_seconds,
        "encoding_documents_per_second": len(texts) / encode_seconds if encode_seconds else 0.0,
        "encoding_tokens_per_second": total_tokens / encode_seconds if encode_seconds else 0.0,
        "decoding_seconds": decode_seconds,
        "decoding_tokens_per_second": total_tokens / decode_seconds if decode_seconds else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Saved DatasetDict with train/validation/test splits")
    parser.add_argument("tokenizer", help="Saved tokenizer JSON")
    parser.add_argument("output", help="Path to write metrics JSON")
    parser.add_argument("--max-documents", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_documents < 1:
        parser.error("--max-documents must be at least 1")

    dataset = load_from_disk(args.dataset)
    if not isinstance(dataset, DatasetDict):
        raise ValueError("dataset must be a saved DatasetDict with named splits")
    tokenizer = BytePairTokenizer.load(args.tokenizer)

    report: dict[str, Any] = {
        "tokenizer": str(args.tokenizer),
        "tokenizer_settings": {
            "type": "byte_level_bpe",
            "format_version": tokenizer.FORMAT_VERSION,
            "vocabulary_size": tokenizer.vocab_size,
            "special_tokens": tokenizer.special_tokens,
            "byte_offset": tokenizer.byte_offset,
        },
        "dataset": str(args.dataset),
        "vocabulary_size": tokenizer.vocab_size,
        "seed": args.seed,
        "max_documents_per_split": args.max_documents,
        "sampling": "seeded random document sample per split",
        "splits": {},
    }
    for split_name in ("train", "validation", "test"):
        if split_name not in dataset:
            continue
        texts = _sample_texts(
            dataset[split_name],
            limit=args.max_documents,
            seed=args.seed,
        )
        report["splits"][split_name] = evaluate_split(tokenizer, texts)

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved metrics to {destination}")


if __name__ == "__main__":
    main()
