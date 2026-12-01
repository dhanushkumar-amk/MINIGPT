"""Generate text from a saved MiniGPT checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from inference.generation import generate_text
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer


def _load_checkpoint(path: str | Path, config: GPTConfig) -> dict[str, Any]:
    try:
        checkpoint: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    saved_config = checkpoint.get("model_config")
    if saved_config is not None and saved_config != config.to_dict():
        raise ValueError(f"model config does not match checkpoint {path}")
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Model checkpoint with model_state_dict")
    parser.add_argument("tokenizer", help="Saved BPE tokenizer JSON")
    parser.add_argument("prompt")
    parser.add_argument("--model-config", default="configs/medium.yaml")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")

    config = GPTConfig.from_yaml(args.model_config)
    tokenizer = BytePairTokenizer.load(args.tokenizer)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("tokenizer vocabulary size does not match model configuration")
    checkpoint = _load_checkpoint(args.checkpoint, config)
    model = GPTModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(generate_text(model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens))


if __name__ == "__main__":
    main()
