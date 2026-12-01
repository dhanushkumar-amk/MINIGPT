"""Train the educational BPE tokenizer on a saved training split."""

from __future__ import annotations

import argparse
import random

from datasets import load_from_disk

from tokenizer.bpe import BytePairTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        help="Saved Hugging Face Dataset or DatasetDict; only its train split is used",
    )
    parser.add_argument("output", help="Output tokenizer JSON path")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--max-documents", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text-field", default="text")
    args = parser.parse_args()

    dataset = load_from_disk(args.dataset)
    if hasattr(dataset, "keys"):
        if "train" not in dataset:
            raise ValueError("dataset must contain a train split")
        dataset = dataset["train"]
    if args.text_field not in dataset.column_names:
        raise ValueError(f"dataset has no {args.text_field!r} column")

    count = min(len(dataset), args.max_documents)
    indices = list(range(len(dataset)))
    random.Random(args.seed).shuffle(indices)
    selected = dataset.select(indices[:count])
    texts = selected[args.text_field]

    tokenizer = BytePairTokenizer().train(
        texts,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        progress_interval=250,
    )
    tokenizer.save(args.output)
    print(f"Saved tokenizer with {tokenizer.vocab_size:,} tokens to {args.output}")
    print(f"Training documents: {count:,}; seed: {args.seed}")


if __name__ == "__main__":
    main()
