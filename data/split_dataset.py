"""Create reproducible train, validation, and test splits for text data."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Sequence

from datasets import Dataset, DatasetDict, load_from_disk

from data.load_documents import clean_documents, load_documents


DEFAULT_RATIOS = {"train": 0.9, "validation": 0.05, "test": 0.05}


def _validate_ratios(ratios: dict[str, float]) -> None:
    if set(ratios) != {"train", "validation", "test"}:
        raise ValueError("ratios must define train, validation, and test")
    if any(ratio <= 0 or ratio >= 1 for ratio in ratios.values()):
        raise ValueError("each split ratio must be greater than 0 and less than 1")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("split ratios must add up to 1.0")


def split_documents(
    documents: Sequence[str],
    *,
    seed: int = 42,
    ratios: dict[str, float] | None = None,
) -> tuple[dict[str, list[str]], dict[str, int | float]]:
    """Clean, shuffle with a fixed seed, and split documents without overlap."""
    selected_ratios = dict(ratios or DEFAULT_RATIOS)
    _validate_ratios(selected_ratios)
    cleaned, cleaning_stats = clean_documents(list(documents))
    if len(cleaned) < 3:
        raise ValueError("at least three non-empty unique documents are required")

    shuffled = list(cleaned)
    random.Random(seed).shuffle(shuffled)

    train_end = int(len(shuffled) * selected_ratios["train"])
    validation_end = train_end + int(len(shuffled) * selected_ratios["validation"])
    # Give rounding remainder to test, and ensure all three splits are non-empty.
    train_end = max(1, min(train_end, len(shuffled) - 2))
    validation_end = max(train_end + 1, min(validation_end, len(shuffled) - 1))
    splits = {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:validation_end],
        "test": shuffled[validation_end:],
    }

    stats: dict[str, int | float] = {
        **cleaning_stats,
        "seed": seed,
        "train_documents": len(splits["train"]),
        "validation_documents": len(splits["validation"]),
        "test_documents": len(splits["test"]),
    }
    return splits, stats


def split_huggingface_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    text_field: str = "text",
) -> dict[str, int | float]:
    """Split a saved Hugging Face dataset, retaining an existing validation split.

    If the source has a validation split, that split is preserved as validation
    and the source training split is divided into train/test. Otherwise all
    source documents are split using the default 90/5/5 ratios.
    """
    source = load_from_disk(str(source_dir))
    if isinstance(source, Dataset):
        source_splits = {"train": source}
    elif isinstance(source, DatasetDict):
        source_splits = dict(source)
    else:
        raise ValueError(f"Unsupported Hugging Face dataset saved at {source_dir}")

    if "train" not in source_splits:
        raise ValueError("Saved dataset must include a 'train' split")

    train_texts = source_splits["train"][text_field]
    original_validation = source_splits.get("validation")
    if original_validation is None:
        splits, stats = split_documents(train_texts, seed=seed)
    else:
        validation_texts = original_validation[text_field]
        cleaned_validation, validation_cleaning = clean_documents(validation_texts)
        cleaned_train, train_cleaning = clean_documents(train_texts)
        validation_set = set(cleaned_validation)
        training_only = [text for text in cleaned_train if text not in validation_set]
        cross_split_duplicates = len(cleaned_train) - len(training_only)
        if len(training_only) < 2:
            raise ValueError("at least two unique training documents must remain")

        shuffled = list(training_only)
        random.Random(seed).shuffle(shuffled)
        train_end = max(1, min(int(len(shuffled) * 0.95), len(shuffled) - 1))
        combined_train = shuffled[:train_end]
        test_texts = shuffled[train_end:]
        splits = {
            "train": combined_train,
            "validation": cleaned_validation,
            "test": test_texts,
        }
        stats = {
            "documents_kept": len(combined_train) + len(cleaned_validation) + len(test_texts),
            "empty_documents_removed": (
                train_cleaning["empty_documents_removed"]
                + validation_cleaning["empty_documents_removed"]
            ),
            "duplicate_documents_removed": (
                train_cleaning["duplicate_documents_removed"]
                + validation_cleaning["duplicate_documents_removed"]
                + cross_split_duplicates
            ),
            "seed": seed,
            "train_documents": len(combined_train),
            "validation_documents": len(cleaned_validation),
            "test_documents": len(test_texts),
        }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset_dict = DatasetDict(
        {
            split_name: Dataset.from_dict({text_field: texts})
            for split_name, texts in splits.items()
        }
    )
    dataset_dict.save_to_disk(str(output / "dataset"))
    stats["seed"] = seed
    (output / "statistics.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def split_local_files(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    recursive: bool = False,
    text_field: str = "text",
) -> dict[str, int | float]:
    documents = load_documents(
        source_path,
        recursive=recursive,
        text_field=text_field,
        remove_duplicates=False,
    )
    splits, stats = split_documents(documents, seed=seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for split_name, texts in splits.items():
        Dataset.from_dict({text_field: texts}).save_to_disk(str(output / split_name))
    (output / "statistics.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Input file, folder, or saved HF dataset")
    parser.add_argument("output", help="Output folder for processed splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument(
        "--huggingface-dataset",
        action="store_true",
        help="Treat source as a Hugging Face dataset saved with save_to_disk",
    )
    args = parser.parse_args()

    if args.huggingface_dataset:
        stats = split_huggingface_dataset(
            args.source,
            args.output,
            seed=args.seed,
            text_field=args.text_field,
        )
    else:
        stats = split_local_files(
            args.source,
            args.output,
            seed=args.seed,
            recursive=args.recursive,
            text_field=args.text_field,
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
