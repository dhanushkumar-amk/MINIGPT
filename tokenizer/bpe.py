"""Educational byte-level BPE tokenizer implemented with the Python stdlib."""

from __future__ import annotations

import json
import heapq
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable


DEFAULT_SPECIAL_TOKENS = [
    "<bos>",
    "<eos>",
    "<pad>",
    "<unk>",
    "<user>",
    "<assistant>",
    "<system>",
]


class BytePairTokenizer:
    """Trainable byte-level BPE with UTF-8-safe round-trip decoding.

    Text is first divided into whitespace and non-whitespace chunks. BPE merges
    are learned over UTF-8 bytes within each chunk, so a token never spans a
    whitespace boundary. The byte alphabet guarantees every Unicode string can
    be encoded without an unknown character.
    """

    FORMAT_VERSION = 1

    def __init__(self, *, special_tokens: Iterable[str] | None = None) -> None:
        self.special_tokens = list(special_tokens or DEFAULT_SPECIAL_TOKENS)
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("special tokens must be unique")
        self.special_to_id = {token: i for i, token in enumerate(self.special_tokens)}
        self.byte_offset = len(self.special_tokens)
        self.id_to_bytes: list[bytes | None] = [None] * self.byte_offset
        self.id_to_bytes.extend(bytes([value]) for value in range(256))
        self.merges: list[tuple[int, int]] = []
        self._merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        self._special_pattern = re.compile(
            "(" + "|".join(re.escape(token) for token in sorted(self.special_tokens, key=len, reverse=True)) + ")"
        )
        self._chunks_pattern = re.compile(r"\s+|[^\s]+", flags=re.UNICODE)

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_bytes)

    @property
    def is_trained(self) -> bool:
        return bool(self.merges)

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = [self.byte_offset + byte for byte in chunk.encode("utf-8")]
        while len(ids) > 1:
            candidates = [
                (self._merge_ranks[(left, right)][0], index, self._merge_ranks[(left, right)][1])
                for index, (left, right) in enumerate(zip(ids, ids[1:]))
                if (left, right) in self._merge_ranks
            ]
            if not candidates:
                break
            _, index, merged_id = min(candidates)
            left, right = self.merges[merged_id - (self.byte_offset + 256)]
            pair = (left, right)
            ids = self._merge_sequence(ids, pair, merged_id)
        return ids

    @staticmethod
    def _merge_sequence(
        sequence: list[int], pair: tuple[int, int], merged_id: int
    ) -> list[int]:
        merged: list[int] = []
        index = 0
        while index < len(sequence):
            if (
                index + 1 < len(sequence)
                and sequence[index] == pair[0]
                and sequence[index + 1] == pair[1]
            ):
                merged.append(merged_id)
                index += 2
            else:
                merged.append(sequence[index])
                index += 1
        return merged

    def train(
        self,
        texts: Iterable[str],
        *,
        vocab_size: int = 8192,
        min_frequency: int = 2,
        progress_interval: int = 0,
    ) -> "BytePairTokenizer":
        """Learn frequent adjacent-byte merges from training text."""
        minimum_size = self.byte_offset + 256
        if vocab_size < minimum_size:
            raise ValueError(f"vocab_size must be at least {minimum_size}")
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")

        chunk_counts: Counter[str] = Counter()
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("all training examples must be strings")
            # Special tokens are reserved and are not used to learn byte merges.
            for part in self._special_pattern.split(text):
                if not part or part in self.special_to_id:
                    continue
                chunk_counts.update(self._chunks_pattern.findall(part))

        sequences: dict[tuple[int, ...], int] = {}
        for chunk, count in chunk_counts.items():
            sequence = tuple(self.byte_offset + value for value in chunk.encode("utf-8"))
            sequences[sequence] = sequences.get(sequence, 0) + count

        target_merges = vocab_size - minimum_size
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_sequences: dict[tuple[int, int], set[tuple[int, ...]]] = {}
        versions: Counter[tuple[int, int]] = Counter()
        heap: list[tuple[int, tuple[int, int], int]] = []

        def add_sequence(sequence: tuple[int, ...], count: int) -> None:
            for pair in zip(sequence, sequence[1:]):
                pair_counts[pair] += count
                pair_sequences.setdefault(pair, set()).add(sequence)

        def remove_sequence(sequence: tuple[int, ...], count: int) -> None:
            for pair in zip(sequence, sequence[1:]):
                pair_counts[pair] -= count
                members = pair_sequences.get(pair)
                if members is not None:
                    members.discard(sequence)
                    if not members:
                        pair_sequences.pop(pair, None)
                if pair_counts[pair] <= 0:
                    pair_counts.pop(pair, None)

        for sequence, count in sequences.items():
            add_sequence(sequence, count)
        for pair, frequency in pair_counts.items():
            heapq.heappush(heap, (-frequency, pair, versions[pair]))

        while len(self.merges) < target_merges:
            best_pair: tuple[int, int] | None = None
            frequency = 0
            while heap:
                negative_frequency, candidate, version = heapq.heappop(heap)
                if (
                    version == versions[candidate]
                    and pair_counts.get(candidate, 0) == -negative_frequency
                ):
                    best_pair = candidate
                    frequency = -negative_frequency
                    break
            if best_pair is None:
                break
            if frequency < min_frequency:
                break

            merged_id = len(self.id_to_bytes)
            left_bytes = self.id_to_bytes[best_pair[0]]
            right_bytes = self.id_to_bytes[best_pair[1]]
            if left_bytes is None or right_bytes is None:
                raise RuntimeError("special token unexpectedly appeared in a BPE merge")
            self.id_to_bytes.append(left_bytes + right_bytes)
            self.merges.append(best_pair)

            affected = list(pair_sequences.get(best_pair, ()))
            replacements: Counter[tuple[int, ...]] = Counter()
            touched_pairs: set[tuple[int, int]] = set()
            for sequence in affected:
                count = sequences.pop(sequence)
                touched_pairs.update(zip(sequence, sequence[1:]))
                remove_sequence(sequence, count)
                updated = tuple(self._merge_sequence(list(sequence), best_pair, merged_id))
                replacements[updated] += count
            for sequence, count in replacements.items():
                sequences[sequence] = sequences.get(sequence, 0) + count
                touched_pairs.update(zip(sequence, sequence[1:]))
                add_sequence(sequence, count)

            # Push one fresh heap entry per changed pair, rather than one per
            # occurrence; this keeps stale entries bounded during large runs.
            for pair in touched_pairs:
                versions[pair] += 1
                if pair in pair_counts:
                    heapq.heappush(
                        heap,
                        (-pair_counts[pair], pair, versions[pair]),
                    )

            if progress_interval and len(self.merges) % progress_interval == 0:
                print(
                    f"\rBPE merges: {len(self.merges):,}/{target_merges:,}",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )

        self._rebuild_merge_ranks()
        if progress_interval:
            print(
                f"\rBPE merges: {len(self.merges):,}/{target_merges:,} complete",
                file=sys.stderr,
                flush=True,
            )
        return self

    def _rebuild_merge_ranks(self) -> None:
        start_id = self.byte_offset + 256
        self._merge_ranks = {
            pair: (rank, start_id + rank) for rank, pair in enumerate(self.merges)
        }

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Convert text to token IDs, keeping configured special tokens atomic."""
        result: list[int] = []
        if add_bos:
            result.append(self.special_to_id["<bos>"])
        for part in self._special_pattern.split(text):
            if not part:
                continue
            special_id = self.special_to_id.get(part)
            if special_id is not None:
                result.append(special_id)
                continue
            for chunk in self._chunks_pattern.findall(part):
                result.extend(self._encode_chunk(chunk))
        if add_eos:
            result.append(self.special_to_id["<eos>"])
        return result

    def decode(self, token_ids: Iterable[int], *, skip_special_tokens: bool = False) -> str:
        """Convert token IDs back to text."""
        byte_buffer = bytearray()
        pieces: list[str] = []

        def flush_bytes() -> None:
            if byte_buffer:
                pieces.append(byte_buffer.decode("utf-8", errors="replace"))
                byte_buffer.clear()

        for token_id in token_ids:
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"token ID {token_id} is outside this vocabulary")
            token_bytes = self.id_to_bytes[token_id]
            if token_bytes is None:
                flush_bytes()
                if not skip_special_tokens:
                    pieces.append(self.special_tokens[token_id])
            else:
                byte_buffer.extend(token_bytes)
        flush_bytes()
        return "".join(pieces)

    def save(self, path: str | Path) -> None:
        """Save the vocabulary and merge rules as JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.FORMAT_VERSION,
            "type": "byte_level_bpe",
            "special_tokens": self.special_tokens,
            "byte_offset": self.byte_offset,
            "tokens": [None if value is None else value.hex() for value in self.id_to_bytes],
            "merges": [list(pair) for pair in self.merges],
        }
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BytePairTokenizer":
        """Load a tokenizer saved with :meth:`save`."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("unsupported tokenizer format version")
        tokenizer = cls(special_tokens=payload["special_tokens"])
        tokenizer.byte_offset = payload["byte_offset"]
        tokenizer.id_to_bytes = [
            None if value is None else bytes.fromhex(value) for value in payload["tokens"]
        ]
        tokenizer.merges = [tuple(pair) for pair in payload["merges"]]
        tokenizer._rebuild_merge_ranks()
        return tokenizer
