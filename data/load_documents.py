"""Load text documents from plain text, JSON, and JSONL files."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any, Iterator

from datasets import Dataset, DatasetDict, load_from_disk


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


def normalize_text(
    text: str,
    *,
    unicode_form: str = "NFC",
    collapse_whitespace: bool = True,
) -> str:
    """Normalize Unicode and whitespace in one document.

    NFC combines canonically equivalent character sequences. When
    ``collapse_whitespace`` is enabled, runs of whitespace (including newlines
    and tabs) become a single space and leading/trailing whitespace is removed.
    """
    if unicode_form not in {"NFC", "NFD", "NFKC", "NFKD"}:
        raise ValueError("unicode_form must be NFC, NFD, NFKC, or NFKD")

    normalized = unicodedata.normalize(unicode_form, text)
    if collapse_whitespace:
        normalized = " ".join(normalized.split())
    return normalized


def clean_documents(
    documents: Iterator[str] | list[str],
    *,
    remove_duplicates: bool = True,
) -> tuple[list[str], dict[str, int]]:
    """Remove empty documents and optionally exact duplicates.

    Duplicate detection runs after Unicode/whitespace normalization, so texts
    that differ only by those forms are treated as duplicates. The first
    occurrence is retained, preserving input order.

    Returns the cleaned documents and counts useful for dataset statistics.
    """
    cleaned: list[str] = []
    seen: set[str] = set()
    empty_removed = 0
    duplicates_removed = 0

    for document in documents:
        normalized = normalize_text(document)
        if not normalized:
            empty_removed += 1
            continue
        if remove_duplicates and normalized in seen:
            duplicates_removed += 1
            continue
        seen.add(normalized)
        cleaned.append(normalized)

    return cleaned, {
        "documents_kept": len(cleaned),
        "empty_documents_removed": empty_removed,
        "duplicate_documents_removed": duplicates_removed,
    }


def _read_saved_hf_dataset(path: Path, *, text_field: str) -> list[str]:
    """Load a Hugging Face Dataset or DatasetDict saved with save_to_disk."""
    saved = load_from_disk(str(path))
    splits = saved.values() if isinstance(saved, DatasetDict) else [saved]
    documents: list[str] = []

    for split in splits:
        if not isinstance(split, Dataset):
            raise ValueError(f"Unsupported saved dataset type in {path}")
        if text_field not in split.column_names:
            raise ValueError(
                f"Saved dataset at {path} has no {text_field!r} column; "
                f"available columns: {', '.join(split.column_names)}"
            )
        # Read in batches to avoid holding a second full copy of large corpora
        # in memory while loading them.
        for start in range(0, len(split), 10_000):
            for value in split[start : start + 10_000][text_field]:
                if not isinstance(value, str):
                    raise ValueError(
                        f"Expected string values in column {text_field!r} in {path}"
                    )
                documents.append(value)
    return documents


def _is_saved_hf_dataset(path: Path) -> bool:
    """Check for the metadata files written by Dataset.save_to_disk."""
    if not (path / "state.json").is_file():
        return False
    if (path / "dataset_info.json").is_file():
        return True
    # DatasetDict directories contain one subdirectory per split, each with
    # dataset_info.json and state.json.
    return any(
        child.is_dir()
        and (child / "dataset_info.json").is_file()
        and (child / "state.json").is_file()
        for child in path.iterdir()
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
    normalize: bool = True,
    unicode_form: str = "NFC",
    collapse_whitespace: bool = True,
    remove_empty: bool = True,
    remove_duplicates: bool = True,
) -> list[str]:
    """Load documents from a file or directory.

    Supported formats are UTF-8 ``.txt``, ``.json``, and ``.jsonl``. A plain
    text file is treated as one document. JSON accepts a string, a mapping with
    ``text_field``, a list of such records, or ``{"data": [...]}``. JSONL
    accepts one string or mapping per nonblank line.

    A directory saved by Hugging Face Datasets ``save_to_disk`` is also loaded
    when it contains ``dataset_info.json`` and ``state.json``. For a normal
    directory, files are read in sorted path order. Set ``recursive`` to
    include nested directories. Unsupported files are skipped in a folder;
    passing an unsupported file directly raises ``ValueError``.

    By default, every document is normalized to Unicode NFC and whitespace is
    collapsed to single spaces with leading/trailing whitespace removed. Set
    ``normalize=False`` to preserve the original text, or configure
    ``unicode_form`` and ``collapse_whitespace`` separately. Empty documents
    and exact duplicates are removed by default. Duplicate removal uses
    additional memory for the set of unique documents. Set
    ``remove_duplicates=False`` to keep repeats, or call ``clean_documents``
    when you need removal counts.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Input path does not exist: {source}")

    documents: list[str] = []
    if source.is_dir():
        if _is_saved_hf_dataset(source):
            documents = _read_saved_hf_dataset(source, text_field=text_field)
            files = []
        else:
            pattern = "**/*" if recursive else "*"
            files = sorted(item for item in source.glob(pattern) if item.is_file())
    else:
        files = [source]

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

    if normalize:
        documents = [
            normalize_text(
                document,
                unicode_form=unicode_form,
                collapse_whitespace=collapse_whitespace,
            )
            for document in documents
        ]

    if remove_empty:
        documents = [document for document in documents if document.strip()]
    if remove_duplicates:
        documents, _ = clean_documents(documents, remove_duplicates=True)

    return documents
