"""Small lexical retriever for local TechQA question/answer records."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any


_WORD = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do",
    "does", "for", "from", "how", "i", "in", "is", "it", "my", "of", "on",
    "or", "the", "to", "was", "what", "when", "where", "which", "who", "why",
    "with", "would", "you", "your",
}


def _terms(text: str) -> list[str]:
    return [term for term in _WORD.findall(text.lower()) if term not in _STOP_WORDS]


class TechQARetriever:
    """BM25 retrieval over TechQA questions, returning their verified answer/context."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records: list[dict[str, Any]] = []
        self.term_counts: list[Counter[str]] = []
        document_frequency: Counter[str] = Counter()
        for record in records:
            question = record.get("question")
            answer = record.get("answer")
            if record.get("is_impossible") is True or not isinstance(question, str) or not isinstance(answer, str):
                continue
            terms = _terms(question)
            if len(terms) < 2:
                continue
            counts = Counter(terms)
            self.records.append(record)
            self.term_counts.append(counts)
            document_frequency.update(counts.keys())
        self.document_frequency = document_frequency
        self.average_length = (
            sum(sum(counts.values()) for counts in self.term_counts) / len(self.term_counts)
            if self.term_counts else 0.0
        )

    @classmethod
    def load(cls, path: str | Path) -> "TechQARetriever":
        source = Path(path)
        records = json.loads(source.read_text(encoding="utf-8-sig"))
        if not isinstance(records, list):
            raise ValueError(f"TechQA source must be a JSON array: {source}")
        return cls(records)

    def search(self, query: str, *, min_term_coverage: float = 0.55) -> dict[str, Any] | None:
        query_terms = list(dict.fromkeys(_terms(query)))
        if len(query_terms) < 2 or not self.records:
            return None
        query_weights = {
            term: math.log1p(len(self.records) / (1 + self.document_frequency.get(term, 0)))
            for term in query_terms
        }
        weight_total = sum(query_weights.values())
        if not weight_total:
            return None
        best_index = -1
        best_score = 0.0
        best_coverage = 0.0
        k1, b = 1.5, 0.75
        for index, counts in enumerate(self.term_counts):
            length = sum(counts.values())
            score = 0.0
            matched_weight = 0.0
            for term, query_weight in query_weights.items():
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                matched_weight += query_weight
                idf = math.log1p((len(self.records) - self.document_frequency[term] + 0.5) /
                                 (self.document_frequency[term] + 0.5))
                denominator = frequency + k1 * (1 - b + b * length / max(self.average_length, 1))
                score += idf * frequency * (k1 + 1) / denominator
            coverage = matched_weight / weight_total
            if coverage >= min_term_coverage and score > best_score:
                best_index, best_score, best_coverage = index, score, coverage
        if best_index < 0:
            return None

        record = self.records[best_index]
        contexts = record.get("contexts")
        context = next(
            (item for item in contexts or [] if isinstance(item, dict) and item.get("text")),
            {},
        )
        context_text = str(context.get("text", ""))
        title = next(
            (line.removeprefix("Title:").strip() for line in context_text.splitlines() if line.strip()),
            "TechQA technical support record",
        )
        return {
            "answer": str(record["answer"]).strip(),
            "source_id": str(record.get("id", "")),
            "source_title": title[:240],
            "matched_question": str(record["question"]).strip(),
            "term_coverage": best_coverage,
            "bm25_score": best_score,
        }
