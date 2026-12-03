"""PyTorch datasets for autoregressive next-token language modeling."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset as HFDataset
from datasets import DatasetDict, load_from_disk
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from tokenizer.bpe import BytePairTokenizer


def write_token_stream(
    documents: Iterable[str],
    tokenizer: BytePairTokenizer,
    output_path: str | Path,
    *,
    add_bos: bool = True,
    add_eos: bool = True,
) -> int:
    """Tokenize documents to a compact binary stream without retaining it all.

    The stream uses unsigned 16-bit IDs for vocabularies up to 65,536 tokens
    and unsigned 32-bit IDs for larger vocabularies. Each document can be
    bracketed with BOS/EOS tokens to preserve its boundary.

    Returns the number of token IDs written.
    """
    dtype = np.dtype("<u2" if tokenizer.vocab_size <= 2**16 else "<u4")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    token_count = 0
    with output.open("wb") as stream:
        for document in documents:
            ids = tokenizer.encode(document, add_bos=add_bos, add_eos=add_eos)
            if ids:
                stream.write(np.asarray(ids, dtype=dtype).tobytes())
                token_count += len(ids)
    return token_count


class NextTokenDataset(Dataset[tuple[Tensor, Tensor]]):
    """Return fixed-length input and one-token-shifted target windows.

    ``token_ids`` can be a one-dimensional tensor, NumPy array, integer
    sequence, or a path to a raw token stream made by :func:`write_token_stream`.
    File-backed streams are memory-mapped so the full corpus is not loaded into
    RAM. With the default stride equal to ``context_length``, windows are
    packed consecutively and each has one extra token for its shifted target.
    """

    def __init__(
        self,
        token_ids: Sequence[int] | np.ndarray | Tensor | str | Path,
        context_length: int,
        *,
        stride: int | None = None,
        dtype: str | np.dtype[Any] | None = None,
    ) -> None:
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        if stride is None:
            stride = context_length
        if stride <= 0:
            raise ValueError("stride must be positive")

        self.context_length = context_length
        self.stride = stride
        if isinstance(token_ids, (str, Path)):
            if dtype is None:
                dtype = np.uint16
            self.token_ids = np.memmap(token_ids, mode="r", dtype=dtype)
        elif isinstance(token_ids, Tensor):
            if token_ids.ndim != 1:
                raise ValueError("token_ids tensor must be one-dimensional")
            self.token_ids = token_ids.detach().cpu().numpy()
        else:
            self.token_ids = np.asarray(token_ids)
            if self.token_ids.ndim != 1:
                raise ValueError("token_ids must be one-dimensional")

        window_size = context_length + 1
        self.window_count = max(
            0,
            (len(self.token_ids) - window_size) // stride + 1,
        )

    def __len__(self) -> int:
        return self.window_count

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        if index < 0:
            index += self.window_count
        if index < 0 or index >= self.window_count:
            raise IndexError("dataset index out of range")

        start = index * self.stride
        window = np.array(
            self.token_ids[start : start + self.context_length + 1],
            dtype=np.int64,
            copy=True,
        )
        input_ids = torch.from_numpy(window[:-1])
        target_ids = torch.from_numpy(window[1:])
        return input_ids, target_ids


def load_hf_split(dataset_path: str | Path, split: str) -> HFDataset:
    """Load one named split from a Hugging Face dataset saved to disk."""
    saved = load_from_disk(str(dataset_path))
    if isinstance(saved, DatasetDict):
        if split not in saved:
            raise ValueError(
                f"split {split!r} not found; available splits: {', '.join(saved.keys())}"
            )
        return saved[split]
    if isinstance(saved, HFDataset) and split == "train":
        return saved
    raise ValueError("a named split requires a saved DatasetDict")


def tokenize_hf_split(
    dataset_path: str | Path,
    split: str,
    tokenizer: BytePairTokenizer,
    output_path: str | Path,
    *,
    text_field: str = "text",
    batch_size: int = 1000,
    add_bos: bool = True,
    add_eos: bool = True,
) -> int:
    """Stream one saved Hugging Face text split into a binary token file."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    dataset = load_hf_split(dataset_path, split)
    if text_field not in dataset.column_names:
        raise ValueError(
            f"dataset split has no {text_field!r} column; "
            f"available columns: {', '.join(dataset.column_names)}"
        )

    def documents() -> Iterable[str]:
        for start in range(0, len(dataset), batch_size):
            batch = dataset[start : start + batch_size][text_field]
            for text in batch:
                if not isinstance(text, str):
                    raise ValueError(f"expected string values in {text_field!r} column")
                yield text

    return write_token_stream(
        documents(),
        tokenizer,
        output_path,
        add_bos=add_bos,
        add_eos=add_eos,
    )


def create_dataloader(
    dataset: NextTokenDataset,
    *,
    batch_size: int,
    shuffle: bool,
    drop_last: bool = False,
    num_workers: int = 0,
) -> DataLoader[tuple[Tensor, Tensor]]:
    """Create a PyTorch DataLoader for next-token input/target batches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        # Iterator worker-seed generation must not consume the model/dropout RNG.
        generator=torch.Generator().manual_seed(42),
    )
