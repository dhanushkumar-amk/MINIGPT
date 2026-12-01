"""Dataset and batching helpers for supervised instruction fine-tuning."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset

from tokenizer.bpe import BytePairTokenizer


class InstructionSFTDataset(Dataset[tuple[Tensor, Tensor]]):
    """Encode prepared prompts and responses with response-only target labels.

    Each item returns ``(input_ids, labels)``. Labels aligned to prompt tokens
    are set to ``-100`` so PyTorch cross-entropy ignores them. Response tokens
    and EOS remain supervised.
    """

    def __init__(
        self,
        records: Sequence[dict[str, str]],
        tokenizer: BytePairTokenizer,
        *,
        context_length: int,
    ) -> None:
        if context_length < 3:
            raise ValueError("context_length must be at least 3")
        self.context_length = context_length
        self.pad_id = tokenizer.special_to_id["<pad>"]
        self.examples: list[tuple[list[int], list[int]]] = []
        eos_id = tokenizer.special_to_id["<eos>"]
        bos_id = tokenizer.special_to_id["<bos>"]

        for index, record in enumerate(records, start=1):
            prompt = record.get("prompt")
            response = record.get("response")
            if not isinstance(prompt, str) or not isinstance(response, str) or not response:
                raise ValueError(f"SFT record {index} needs non-empty prompt and response strings")

            prompt_ids = tokenizer.encode(prompt)
            response_ids = tokenizer.encode(response)
            if not prompt_ids or not response_ids:
                raise ValueError(f"SFT record {index} encodes to an empty prompt or response")

            # Keep BOS and the end of the prompt (including the assistant marker)
            # when a prompt must be shortened to leave room for a response.
            if len(prompt_ids) >= self.context_length:
                prompt_ids = [bos_id] + prompt_ids[-(self.context_length - 2) :]

            response_capacity = self.context_length + 1 - len(prompt_ids)
            response_ids = response_ids[: max(1, response_capacity - 1)]
            full_ids = prompt_ids + response_ids + [eos_id]
            full_ids = full_ids[: self.context_length + 1]
            if len(full_ids) <= len(prompt_ids):
                raise ValueError(f"SFT record {index} has no response token within context length")

            inputs = full_ids[:-1]
            labels = full_ids[1:]
            prompt_target_count = max(0, len(prompt_ids) - 1)
            labels[:prompt_target_count] = [-100] * prompt_target_count
            self.examples.append((inputs, labels))

        if not self.examples:
            raise ValueError("SFT dataset must contain at least one prepared example")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        input_ids, labels = self.examples[index]
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def collate_sft_batch(
    batch: Sequence[tuple[Tensor, Tensor]],
    *,
    pad_id: int,
) -> tuple[Tensor, Tensor]:
    """Right-pad SFT inputs while masking all padding labels with ``-100``."""
    if not batch:
        raise ValueError("cannot collate an empty SFT batch")
    max_length = max(input_ids.numel() for input_ids, _ in batch)
    input_batch = torch.full((len(batch), max_length), pad_id, dtype=torch.long)
    label_batch = torch.full((len(batch), max_length), -100, dtype=torch.long)
    for row, (input_ids, labels) in enumerate(batch):
        length = input_ids.numel()
        input_batch[row, :length] = input_ids
        label_batch[row, :length] = labels
    return input_batch, label_batch
