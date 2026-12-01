"""Download NVIDIA TechQA-RAG-Eval and make reproducible SFT/evaluation splits."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from data.load_documents import normalize_text


DATASET_ID = "nvidia/TechQA-RAG-Eval"


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _clean_contexts(contexts: Any, tokenizer: Any, max_tokens: int) -> str:
    if not isinstance(contexts, list):
        return ""
    chunks = []
    for context in contexts:
        if isinstance(context, dict) and isinstance(context.get("text"), str):
            text = normalize_text(context["text"])
            if text:
                chunks.append(text)
    # Keep prompts small enough for the project's 256-token medium context.
    context = "\n\n".join(chunks)
    return tokenizer.decode(tokenizer.encode(context)[:max_tokens])


def _fit_prompt(
    question: str,
    context: str,
    tokenizer: Any,
    *,
    prompt_token_limit: int,
) -> str:
    """Trim prompt fields until the complete chat prompt fits its token budget."""
    question_ids = tokenizer.encode(question)[:160]
    context_ids = tokenizer.encode(context)[:64]
    instruction = "Use the documentation to answer. If it does not answer the question, say so."

    def format_prompt() -> str:
        question_text = tokenizer.decode(question_ids)
        context_text = tokenizer.decode(context_ids)
        user_text = (
            f"{instruction}\n\nQuestion:\n{question_text}"
            f"\n\nDocumentation:\n{context_text}"
        )
        return f"<bos>\n<user>\n{user_text}\n<assistant>\n"

    for _ in range(4):
        prompt = format_prompt()
        excess = len(tokenizer.encode(prompt)) - prompt_token_limit
        if excess <= 0:
            return prompt
        trim = excess + 4  # leave a small margin for BPE boundary changes
        if len(question_ids) > 24:
            question_ids = question_ids[: max(24, len(question_ids) - trim)]
        elif context_ids:
            context_ids = context_ids[: max(0, len(context_ids) - trim)]
        else:
            break
    raise ValueError("Prompt cannot fit within the configured prompt token limit")


def prepare(
    output_dir: str | Path,
    *,
    seed: int = 42,
    tokenizer_path: str | Path = "tokenizer/tokenizer.json",
    max_context_tokens: int = 96,
    prompt_token_limit: int = 190,
) -> dict[str, Any]:
    """Download the official dataset and save raw plus 80/10/10 derived splits."""
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError("Install Hugging Face Datasets with `pip install datasets`.") from error

    from tokenizer.bpe import BytePairTokenizer

    tokenizer = BytePairTokenizer.load(tokenizer_path)

    raw_dir = Path("data/raw/techqa")
    raw_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(DATASET_ID, split="train")
    raw_records = [dict(row) for row in dataset]
    with (raw_dir / "train.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(raw_records, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    eligible: list[dict[str, Any]] = []
    excluded_impossible = 0
    excluded_missing = 0
    seen: set[tuple[str, str]] = set()
    duplicates = 0
    for row in raw_records:
        if row.get("is_impossible") is True:
            excluded_impossible += 1
            continue
        question = normalize_text(row.get("question", "")) if isinstance(row.get("question"), str) else ""
        answer = normalize_text(row.get("answer", "")) if isinstance(row.get("answer"), str) else ""
        context = _clean_contexts(row.get("contexts"), tokenizer, max_context_tokens)
        if not question or not answer or not context:
            excluded_missing += 1
            continue
        key = (re.sub(r"\s+", " ", question).casefold(), re.sub(r"\s+", " ", answer).casefold())
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        prompt = _fit_prompt(
            question,
            context,
            tokenizer,
            prompt_token_limit=prompt_token_limit,
        )
        eligible.append(
            {
                "id": row.get("id", ""),
                "prompt": prompt,
                "response": answer,
                "text": f"{prompt}{answer}\n<eos>",
            }
        )

    random.Random(seed).shuffle(eligible)
    count = len(eligible)
    train_end = int(count * 0.8)
    validation_end = train_end + int(count * 0.1)
    splits = {
        "train": eligible[:train_end],
        "validation": eligible[train_end:validation_end],
        "test": eligible[validation_end:],
    }
    destination = Path(output_dir)
    for name, records in splits.items():
        _write_jsonl(destination / f"{name}.jsonl", records)

    stats = {
        "dataset": DATASET_ID,
        "license": "Apache-2.0 (dataset card declaration)",
        "seed": seed,
        "split_method": "seeded shuffle; 80/10/10 train/validation/test",
        "raw_records": len(raw_records),
        "answerable_with_context": count,
        "excluded_impossible": excluded_impossible,
        "excluded_missing_question_answer_or_context": excluded_missing,
        "duplicates_removed": duplicates,
        "splits": {name: len(records) for name, records in splits.items()},
        "tokenizer_path": str(tokenizer_path),
        "max_context_tokens": max_context_tokens,
        "prompt_token_limit": prompt_token_limit,
        "raw_file": str(raw_dir / "train.json"),
        "prepared_dir": str(destination),
    }
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "statistics.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/processed/techqa")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--max-context-tokens", type=int, default=96)
    parser.add_argument("--prompt-token-limit", type=int, default=190)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(
                args.output_dir,
                seed=args.seed,
                tokenizer_path=args.tokenizer,
                max_context_tokens=args.max_context_tokens,
                prompt_token_limit=args.prompt_token_limit,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
