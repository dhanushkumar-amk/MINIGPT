"""Inspect generated text for repetition, relevance proxies, and EOS behavior."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Any

import torch

from inference.generation import generate_tokens
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer


WORD_PATTERN = re.compile(r"[\w']+", flags=re.UNICODE)


def _load_jsonl(path: str | Path) -> list[dict[str, str]]:
    records = []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL at line {line_number}: {error.msg}") from error
            if not isinstance(record, dict) or not isinstance(record.get("prompt"), str):
                raise ValueError(f"expected a prompt field at JSONL line {line_number}")
            if not isinstance(record.get("response"), str):
                raise ValueError(f"expected a response field at JSONL line {line_number}")
            records.append(record)
    if not records:
        raise ValueError("evaluation data contains no records")
    return records


def _load_model(path: str | Path, config: GPTConfig, device: torch.device) -> GPTModel:
    try:
        checkpoint: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    saved_config = checkpoint.get("model_config")
    if saved_config is not None and not config.matches_saved_dict(saved_config):
        raise ValueError(f"model config does not match checkpoint {path}")
    model = GPTModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


def _words(text: str) -> list[str]:
    return [word.lower() for word in WORD_PATTERN.findall(text) if not word.startswith("<")]


def _overlap_precision(generated: list[str], reference: list[str]) -> float:
    if not generated or not reference:
        return 0.0
    reference_set = set(reference)
    return sum(word in reference_set for word in generated) / len(generated)


def _repeated_ngram_rate(words: list[str], n: int = 3) -> float:
    ngrams = [tuple(words[index : index + n]) for index in range(len(words) - n + 1)]
    if not ngrams:
        return 0.0
    return (len(ngrams) - len(set(ngrams))) / len(ngrams)


def _score_text(
    prompt: str,
    reference: str,
    generated: str,
    *,
    generated_ids: list[int],
    eos_id: int,
    max_new_tokens: int,
    reached_context_limit: bool,
) -> dict[str, Any]:
    generated_words = _words(generated)
    prompt_words = _words(re.sub(r"<[^>]+>", " ", prompt))
    reference_words = _words(reference)
    alphanumeric_chars = sum(character.isalnum() for character in generated)
    non_whitespace_chars = sum(not character.isspace() for character in generated)
    repeated_words = len(generated_words) - len(set(generated_words))
    eos_stopped = bool(generated_ids and generated_ids[-1] == eos_id)
    stopped_at_max = (
        not eos_stopped
        and len(generated_ids) >= max_new_tokens
        and not reached_context_limit
    )
    return {
        "generated_text": generated,
        "generated_tokens": len(generated_ids),
        "eos_stopped": eos_stopped,
        "max_length_stopped": stopped_at_max,
        "context_limit_reached": reached_context_limit,
        "nonempty_text": bool(generated.strip()),
        "unique_word_ratio": len(set(generated_words)) / len(generated_words) if generated_words else 0.0,
        "repeated_word_ratio": repeated_words / len(generated_words) if generated_words else 0.0,
        "repeated_trigram_rate": _repeated_ngram_rate(generated_words),
        "prompt_word_overlap_precision": _overlap_precision(generated_words, prompt_words),
        "reference_word_overlap_precision": _overlap_precision(generated_words, reference_words),
        "alphanumeric_character_fraction": (
            alphanumeric_chars / non_whitespace_chars if non_whitespace_chars else 0.0
        ),
        "has_sentence_punctuation": any(mark in generated for mark in ".!?"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Prepared prompt/response JSONL")
    parser.add_argument("tokenizer", help="Saved tokenizer JSON")
    parser.add_argument("checkpoint", help="Model checkpoint")
    parser.add_argument("output", help="JSON output report; a sibling CSV is also written")
    parser.add_argument("--model-config", default="configs/medium.yaml")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or (args.max_examples is not None and args.max_examples <= 0):
        parser.error("max-new-tokens and max-examples must be positive")

    records = _load_jsonl(args.dataset)
    random.Random(args.seed).shuffle(records)
    if args.max_examples is not None:
        records = records[: args.max_examples]
    config = GPTConfig.from_yaml(args.model_config)
    tokenizer = BytePairTokenizer.load(args.tokenizer)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("tokenizer vocabulary size does not match model configuration")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model = _load_model(args.checkpoint, config, device)
    eos_id = tokenizer.special_to_id["<eos>"]
    results: list[dict[str, Any]] = []

    for record in records:
        prompt_ids = tokenizer.encode(record["prompt"])
        if len(prompt_ids) >= config.context_length:
            prompt_ids = prompt_ids[-(config.context_length - 1) :]
        if not prompt_ids:
            prompt_ids = [tokenizer.special_to_id["<bos>"]]
        effective_limit = min(args.max_new_tokens, config.context_length - len(prompt_ids))
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        output = generate_tokens(
            model,
            input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos_id,
            temperature=0,
            use_cache=True,
        )
        generated_ids = output[0, len(prompt_ids) :].tolist()
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        result = {
            "prompt": record["prompt"],
            "reference_response": record["response"],
            **_score_text(
                record["prompt"],
                record["response"],
                generated_text,
                generated_ids=generated_ids,
                eos_id=eos_id,
                max_new_tokens=effective_limit,
                reached_context_limit=(
                    len(prompt_ids) + len(generated_ids) >= config.context_length
                    and not (generated_ids and generated_ids[-1] == eos_id)
                ),
            ),
        }
        results.append(result)

    count = len(results)
    aggregate = {
        "examples": count,
        "eos_stop_rate": sum(item["eos_stopped"] for item in results) / count,
        "max_length_stop_rate": sum(item["max_length_stopped"] for item in results) / count,
        "nonempty_generation_rate": sum(item["nonempty_text"] for item in results) / count,
        "sentence_punctuation_rate": sum(
            item["has_sentence_punctuation"] for item in results
        ) / count,
    }
    for metric in (
        "unique_word_ratio",
        "repeated_word_ratio",
        "repeated_trigram_rate",
        "prompt_word_overlap_precision",
        "reference_word_overlap_precision",
        "alphanumeric_character_fraction",
    ):
        aggregate[f"mean_{metric}"] = sum(item[metric] for item in results) / count

    report = {
        "model": config.name,
        "model_config_path": args.model_config,
        "model_config": config.to_dict(),
        "checkpoint": args.checkpoint,
        "tokenizer": args.tokenizer,
        "dataset": args.dataset,
        "device": str(device),
        "seed": args.seed,
        "decoding": {
            "method": "greedy",
            "temperature": 0.0,
            "top_k": None,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
            "max_new_tokens": args.max_new_tokens,
            "eos_token": "<eos>",
            "eos_stopping": True,
            "kv_cache": True,
        },
        "evaluation_settings": {
            "max_examples": args.max_examples,
            "selection": "seeded shuffle of prepared examples",
            "seed": args.seed,
        },
        "method_note": (
            "Repetition, overlap, character, punctuation, and EOS measures are transparent heuristics. "
            "They are not semantic judgments of coherence or answer quality; inspect per-example text."
        ),
        "aggregate": aggregate,
        "examples": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    fields = [
        "prompt", "reference_response", "generated_text", "generated_tokens", "eos_stopped",
        "max_length_stopped", "context_limit_reached", "nonempty_text", "unique_word_ratio",
        "repeated_word_ratio", "repeated_trigram_rate", "prompt_word_overlap_precision",
        "reference_word_overlap_precision", "alphanumeric_character_fraction",
        "has_sentence_punctuation",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: result[key] for key in fields} for result in results)
    print(json.dumps({"aggregate": aggregate, "output": str(output), "csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()
