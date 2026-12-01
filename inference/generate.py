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
    if saved_config is not None and not config.matches_saved_dict(saved_config):
        raise ValueError(f"model config does not match checkpoint {path}")
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Model checkpoint with model_state_dict")
    parser.add_argument("tokenizer", help="Saved BPE tokenizer JSON")
    parser.add_argument("prompt")
    parser.add_argument("--model-config", default="configs/medium.yaml")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Maximum continuation tokens; generation also stops at EOS or context limit",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="0 selects greedy decoding")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None, help="Seed stochastic sampling")
    parser.add_argument("--no-kv-cache", action="store_true", help="Disable KV caching")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")
    if args.temperature < 0 or (args.top_k is not None and args.top_k <= 0):
        parser.error("temperature must be nonnegative and top-k must be positive")
    if not 0 < args.top_p <= 1 or args.repetition_penalty <= 0:
        parser.error("top-p must be in (0, 1] and repetition penalty must be positive")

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
    generator = None
    if args.seed is not None:
        generator = torch.Generator(device=device).manual_seed(args.seed)
    print(
        generate_text(
            model,
            tokenizer,
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            generator=generator,
            use_cache=not args.no_kv_cache,
        )
    )


if __name__ == "__main__":
    main()
