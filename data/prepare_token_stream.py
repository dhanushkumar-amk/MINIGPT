"""Encode one prepared dataset split into a compact token stream."""

from __future__ import annotations

import argparse

from data.dataset import tokenize_hf_split
from tokenizer.bpe import BytePairTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Saved Hugging Face DatasetDict directory")
    parser.add_argument("split", choices=("train", "validation", "test"))
    parser.add_argument("tokenizer", help="Saved tokenizer JSON path")
    parser.add_argument("output", help="Output binary token stream path")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()

    tokenizer = BytePairTokenizer.load(args.tokenizer)
    token_count = tokenize_hf_split(
        args.dataset,
        args.split,
        tokenizer,
        args.output,
        text_field=args.text_field,
        batch_size=args.batch_size,
    )
    dtype = "uint16" if tokenizer.vocab_size <= 2**16 else "uint32"
    print(f"Wrote {token_count:,} {dtype} token IDs to {args.output}")
    print(
        "Create blocks with: "
        f"NextTokenDataset(r'{args.output}', context_length=256, dtype=np.{dtype})"
    )


if __name__ == "__main__":
    main()
