"""Prepare instruction/response records in MiniGPT's chat format."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from data.load_documents import normalize_text


def load_instruction_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Read instruction records from a JSON array/object or JSONL file."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"instruction dataset file not found: {source}")
    suffix = source.suffix.lower()

    if suffix == ".json":
        try:
            payload = json.loads(source.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON in {source} at line {error.lineno}, column {error.colno}: "
                f"{error.msg}"
            ) from error
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            records = payload["data"]
        elif isinstance(payload, list):
            records = payload
        else:
            records = [payload]
        for index, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                raise ValueError(f"Expected a JSON object in {source} record {index}")
            yield record
        return

    if suffix == ".jsonl":
        with source.open("r", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSONL in {source} at line {line_number}, "
                        f"column {error.colno}: {error.msg}"
                    ) from error
                if not isinstance(record, dict):
                    raise ValueError(
                        f"Expected a JSON object in {source} at line {line_number}"
                    )
                yield record
        return

    raise ValueError(f"Unsupported instruction file type {suffix!r}; use .json or .jsonl")


def prepare_instruction_records(
    records: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Validate, normalize, deduplicate, and format instruction records."""
    prepared: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    duplicates_removed = 0

    for index, record in enumerate(records, start=1):
        instruction = record.get("instruction")
        input_text = record.get("input", "")
        response = record.get("output")
        if not isinstance(instruction, str) or not normalize_text(instruction):
            raise ValueError(f"Record {index}: 'instruction' must be a non-empty string")
        if not isinstance(input_text, str):
            raise ValueError(f"Record {index}: 'input' must be a string when provided")
        if not isinstance(response, str) or not normalize_text(response):
            raise ValueError(f"Record {index}: 'output' must be a non-empty string")

        instruction = normalize_text(instruction)
        input_text = normalize_text(input_text)
        response = normalize_text(response)
        key = (instruction, input_text, response)
        if key in seen:
            duplicates_removed += 1
            continue
        seen.add(key)

        user_text = instruction if not input_text else f"{instruction}\n\n{input_text}"
        prompt = f"<bos>\n<user>\n{user_text}\n<assistant>\n"
        prepared.append(
            {
                "prompt": prompt,
                "response": response,
                "text": f"{prompt}{response}\n<eos>",
            }
        )

    return prepared, {
        "records_written": len(prepared),
        "duplicates_removed": duplicates_removed,
    }


def prepare_instruction_file(
    input_path: str | Path,
    output_path: str | Path,
) -> dict[str, int]:
    """Convert a JSON/JSONL instruction file to formatted JSONL records."""
    prepared, stats = prepare_instruction_records(load_instruction_records(input_path))
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        for record in prepared:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return stats


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Source .json or .jsonl instruction records")
    parser.add_argument("output", help="Prepared chat-format .jsonl output")
    args = parser.parse_args()
    stats = prepare_instruction_file(args.input, args.output)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
