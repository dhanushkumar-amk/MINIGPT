"""Compare greedy generations from pretrained and SFT MiniGPT checkpoints."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch

from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer


def _read_prepared_records(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _load_model(
    checkpoint_path: str | Path,
    config: GPTConfig,
    *,
    device: torch.device,
) -> GPTModel:
    try:
        checkpoint: dict[str, Any] = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    saved_config = checkpoint.get("model_config")
    if saved_config is not None and not config.matches_saved_dict(saved_config):
        raise ValueError(f"model config mismatch for checkpoint {checkpoint_path}")
    model = GPTModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def _generate_greedy(
    model: GPTModel,
    tokenizer: BytePairTokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
) -> str:
    token_ids = tokenizer.encode(prompt)
    if len(token_ids) >= model.config.context_length:
        token_ids = token_ids[-(model.config.context_length - 1) :]
    generated: list[int] = []
    eos_id = tokenizer.special_to_id["<eos>"]

    for _ in range(max_new_tokens):
        input_tensor = torch.tensor(
            [token_ids + generated],
            dtype=torch.long,
            device=next(model.parameters()).device,
        )
        next_id = int(model(input_tensor)[0, -1].argmax().item())
        if next_id == eos_id:
            break
        generated.append(next_id)
        if len(token_ids) + len(generated) >= model.config.context_length:
            break
    return tokenizer.decode(generated, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Prepared chat-format JSONL file")
    parser.add_argument("tokenizer", help="Saved tokenizer JSON")
    parser.add_argument("pretrained_checkpoint")
    parser.add_argument("sft_checkpoint")
    parser.add_argument("output", help="Output comparison JSON")
    parser.add_argument("--model-config", default="configs/medium.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")

    records = _read_prepared_records(args.dataset)
    if len(records) < 2:
        raise ValueError("comparison requires at least two prepared examples")
    random.Random(args.seed).shuffle(records)
    held_out = records[: max(1, round(len(records) * 0.2))]

    config = GPTConfig.from_yaml(args.model_config)
    tokenizer = BytePairTokenizer.load(args.tokenizer)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    pretrained_model = _load_model(args.pretrained_checkpoint, config, device=device)
    sft_model = _load_model(args.sft_checkpoint, config, device=device)

    comparisons = []
    for record in held_out:
        prompt = record["prompt"]
        comparisons.append(
            {
                "prompt": prompt,
                "reference_response": record["response"],
                "pretrained_generation": _generate_greedy(
                    pretrained_model,
                    tokenizer,
                    prompt,
                    max_new_tokens=args.max_new_tokens,
                ),
                "sft_generation": _generate_greedy(
                    sft_model,
                    tokenizer,
                    prompt,
                    max_new_tokens=args.max_new_tokens,
                ),
            }
        )

    report = {
        "model": config.name,
        "model_config_path": args.model_config,
        "model_config": config.to_dict(),
        "pretrained_checkpoint": str(args.pretrained_checkpoint),
        "sft_checkpoint": str(args.sft_checkpoint),
        "tokenizer": args.tokenizer,
        "device": str(device),
        "decoding": {
            "method": "greedy",
            "temperature": 0.0,
            "top_k": None,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
            "max_new_tokens": args.max_new_tokens,
            "eos_token": "<eos>",
            "eos_stopping": True,
            "kv_cache": False,
        },
        "seed": args.seed,
        "held_out_examples": len(comparisons),
        "note": "Qualitative comparison on a tiny instruction dataset; not a quality benchmark.",
        "comparisons": comparisons,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved comparison to {destination}")


if __name__ == "__main__":
    main()
