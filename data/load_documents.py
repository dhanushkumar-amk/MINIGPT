"""Load text documents from plain text, JSON, and JSONL files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator


SUPPORTED_SUFFIXES = {".txt", ".json", ".jsonl"}


def _extract_text(record: Any, *, text_field: str, source: Path) -> str:
    """Extract one document from a string or a mapping with a text field."""
    if isinstance(record, str):
        return record
    if isinstance(record, dict):
        value = record.get(text_field)
        if isinstance(value, str):
            return value
        raise ValueError(
            f"Expected a string field {text_field!r} in JSON record from {source}"
        )
    raise ValueError(
        f"Expected a JSON string or object with a {text_field!r} field in {source}"
    )


def _json_documents(path: Path, *, text_field: str) -> Iterator[str]:
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            payload = json.load(stream)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {path} at line {error.lineno}, column {error.colno}: "
            f"{error.msg}"
        ) from error

    # Accept a single record, a list of records, or an object containing a list
    # under "data". This covers common exported dataset formats.
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        records = payload["data"]
    elif isinstance(payload, list):
        records = payload
    else:
        records = [payload]

    for record in records:
        yield _extract_text(record, text_field=text_field, source=path)


def _jsonl_documents(path: Path, *, text_field: str) -> Iterator[str]:
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSONL in {path} at line {line_number}, "
                    f"column {error.colno}: {error.msg}"
                ) from error
            yield _extract_text(record, text_field=text_field, source=path)


def load_documents(
    path: str | Path,
    *,
    text_field: str = "text",
    recursive: bool = False,
) -> list[str]:
    """Load documents from a file or directory.

    Supported formats are UTF-8 ``.txt``, ``.json``, and ``.jsonl``. A plain
    text file is treated as one document. JSON accepts a string, a mapping with
    ``text_field``, a list of such records, or ``{"data": [...]}``. JSONL
    accepts one string or mapping per nonblank line.

    For a directory, files are read in sorted path order. Set ``recursive``
    to include nested directories. Unsupported files are skipped in a folder;
    passing an unsupported file directly raises ``ValueError``.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Input path does not exist: {source}")

    if source.is_dir():
        pattern = "**/*" if recursive else "*"
        files = sorted(item for item in source.glob(pattern) if item.is_file())
    else:
        files = [source]

    documents: list[str] = []
    for file_path in files:
        suffix = file_path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            if source.is_dir():
                continue
            raise ValueError(
                f"Unsupported file type {suffix!r} for {file_path}; "
                f"supported types are {', '.join(sorted(SUPPORTED_SUFFIXES))}"
            )

        if suffix == ".txt":
            documents.append(file_path.read_text(encoding="utf-8-sig"))
        elif suffix == ".json":
            documents.extend(_json_documents(file_path, text_field=text_field))
        else:
            documents.extend(_jsonl_documents(file_path, text_field=text_field))

    return documents
