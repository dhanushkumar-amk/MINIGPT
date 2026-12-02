"""Build leakage-aware technical-document pretraining splits from TechQA."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_from_disk

from tokenizer.bpe import BytePairTokenizer


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL {path} line {line_number}: {error.msg}") from error
            if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                raise ValueError(f"Expected a record with a string id in {path} line {line_number}")
            records.append(record)
    return records


def _normalize_document(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\u00a0", " ")
    lines = [re.sub(r"[\t ]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(lines).strip()


def _context_docs(
    question_ids: list[str],
    raw_by_id: dict[str, dict[str, Any]],
) -> dict[str, str]:
    documents: dict[str, str] = {}
    for question_id in question_ids:
        record = raw_by_id.get(question_id)
        if record is None:
            raise ValueError(f"Question id {question_id!r} is missing from the raw TechQA file")
        for index, context in enumerate(record.get("contexts") or []):
            if not isinstance(context, dict) or not isinstance(context.get("text"), str):
                continue
            filename = str(context.get("filename") or f"{question_id}-{index}")
            text = _normalize_document(context["text"])
            if text:
                documents.setdefault(filename, text)
    return documents


def prepare(
    *,
    raw_path: str | Path = "data/raw/techqa/train.json",
    qa_dir: str | Path = "data/processed/techqa",
    stories_path: str | Path = "data/processed/tinystories/dataset",
    tokenizer_path: str | Path = "tokenizer/tokenizer.json",
    output_dir: str | Path = "data/processed/techqa_pretraining",
    story_replay_documents: int = 1500,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract train documents, reserve QA validation/test contexts, mix replay text."""
    if story_replay_documents < 0:
        raise ValueError("story_replay_documents must be nonnegative")
    raw_records = json.loads(Path(raw_path).read_text(encoding="utf-8-sig"))
    if not isinstance(raw_records, list):
        raise ValueError(f"Raw TechQA source must be a JSON array: {raw_path}")
    raw_by_id = {str(record.get("id")): record for record in raw_records if isinstance(record, dict)}
    if len(raw_by_id) != len(raw_records):
        raise ValueError("Raw TechQA records must have unique IDs")

    split_records = {
        split: _read_jsonl(Path(qa_dir) / f"{split}.jsonl")
        for split in ("train", "validation", "test")
    }
    split_ids = {name: [record["id"] for record in records] for name, records in split_records.items()}
    docs = {
        split: _context_docs(ids, raw_by_id)
        for split, ids in split_ids.items()
    }
    protected_names = set(docs["validation"]) | set(docs["test"])
    train_docs = {
        name: text for name, text in docs["train"].items() if name not in protected_names
    }
    validation_docs = {
        name: text
        for name, text in docs["validation"].items()
        if name not in docs["train"] and name not in docs["test"]
    }
    test_docs = dict(docs["test"])

    # Deduplicate identical passages across source filenames, reserving them in
    # test, then validation, then train so no held-out text leaks into training.
    def deduplicate_by_text(
        candidates: dict[str, str], seen_hashes: set[str]
    ) -> tuple[dict[str, str], int]:
        kept: dict[str, str] = {}
        duplicates = 0
        for filename, text in sorted(candidates.items()):
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                duplicates += 1
                continue
            seen_hashes.add(digest)
            kept[filename] = text
        return kept, duplicates

    seen_hashes: set[str] = set()
    test_docs, test_duplicates = deduplicate_by_text(test_docs, seen_hashes)
    validation_docs, validation_duplicates = deduplicate_by_text(validation_docs, seen_hashes)
    train_docs, train_duplicates = deduplicate_by_text(train_docs, seen_hashes)

    tokenizer = BytePairTokenizer.load(tokenizer_path)
    story_dataset = load_from_disk(str(stories_path))
    if isinstance(story_dataset, DatasetDict):
        story_train = story_dataset["train"]
    elif isinstance(story_dataset, Dataset):
        story_train = story_dataset
    else:
        raise ValueError(f"Unsupported TinyStories dataset at {stories_path}")
    story_count = min(story_replay_documents, len(story_train))
    story_indices = random.Random(seed).sample(range(len(story_train)), story_count)
    technical_train_hashes = {hashlib.sha256(text.encode("utf-8")).hexdigest() for text in train_docs.values()}
    story_texts = []
    seen_stories = set(technical_train_hashes) | seen_hashes
    for raw_text in story_train.select(story_indices)["text"]:
        text = _normalize_document(raw_text) if isinstance(raw_text, str) else ""
        if not text:
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen_stories:
            continue
        seen_stories.add(digest)
        story_texts.append(text)

    training_rows = [
        {"text": text, "source": f"techqa:{filename}"}
        for filename, text in train_docs.items()
    ] + [
        {"text": text, "source": "tinystories:replay"}
        for text in story_texts
    ]
    random.Random(seed).shuffle(training_rows)
    validation_rows = [
        {"text": text, "source": f"techqa:{filename}"}
        for filename, text in validation_docs.items()
    ]
    test_rows = [
        {"text": text, "source": f"techqa:{filename}"}
        for filename, text in test_docs.items()
    ]
    if min(len(training_rows), len(validation_rows), len(test_rows)) == 0:
        raise ValueError("Technical pretraining requires nonempty train, validation, and test splits")

    dataset = DatasetDict(
        {
            name: Dataset.from_list(rows)
            for name, rows in {
                "train": training_rows,
                "validation": validation_rows,
                "test": test_rows,
            }.items()
        }
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output / "dataset"))

    def count_tokens(rows: list[dict[str, str]]) -> int:
        return sum(len(tokenizer.encode(row["text"], add_bos=True, add_eos=True)) for row in rows)

    technical_train_tokens = count_tokens(
        [{"text": text} for text in train_docs.values()]
    )
    replay_tokens = count_tokens([{"text": text} for text in story_texts])
    stats = {
        "dataset": "nvidia/TechQA-RAG-Eval context documents with TinyStories replay",
        "license": "TechQA dataset card declares Apache-2.0; see DATA_SOURCES.md for IBM source-content note",
        "seed": seed,
        "qa_split_source": str(qa_dir),
        "raw_source": str(raw_path),
        "tokenizer_path": str(tokenizer_path),
        "story_replay_source": str(stories_path),
        "story_replay_requested": story_replay_documents,
        "split_policy": "Context filenames from QA validation/test are excluded from training; exact duplicate passages are reserved test, then validation, then train.",
        "qa_questions": {name: len(ids) for name, ids in split_ids.items()},
        "technical_documents": {
            "train": len(train_docs),
            "validation": len(validation_docs),
            "test": len(test_docs),
        },
        "technical_train_tokens": technical_train_tokens,
        "story_replay_documents_used": len(story_texts),
        "story_replay_tokens": replay_tokens,
        "story_replay_token_fraction": replay_tokens / max(1, technical_train_tokens + replay_tokens),
        "duplicate_passages_removed": {
            "test": test_duplicates,
            "validation": validation_duplicates,
            "train": train_duplicates,
        },
        "dataset_splits": {
            name: {"documents": len(rows), "token_ids": count_tokens(rows)}
            for name, rows in {
                "train": training_rows,
                "validation": validation_rows,
                "test": test_rows,
            }.items()
        },
        "output_dataset": str(output / "dataset"),
    }
    (output / "statistics.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default="data/raw/techqa/train.json")
    parser.add_argument("--qa-dir", default="data/processed/techqa")
    parser.add_argument("--stories", default="data/processed/tinystories/dataset")
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--output-dir", default="data/processed/techqa_pretraining")
    parser.add_argument("--story-replay-documents", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(
                raw_path=args.raw,
                qa_dir=args.qa_dir,
                stories_path=args.stories,
                tokenizer_path=args.tokenizer,
                output_dir=args.output_dir,
                story_replay_documents=args.story_replay_documents,
                seed=args.seed,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
