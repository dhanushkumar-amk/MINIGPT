"""Benchmark generation latency, throughput, and model/cache memory."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from inference.generation import generate_tokens
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer


def _load_checkpoint(path: str | Path, config: GPTConfig) -> dict[str, Any]:
    try:
        checkpoint: dict[str, Any] = torch.load(
            path, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    saved_config = checkpoint.get("model_config")
    if saved_config is not None and not config.matches_saved_dict(saved_config):
        raise ValueError(f"model config does not match checkpoint {path}")
    return checkpoint


def _benchmark_mode(
    model: GPTModel,
    prompt_ids: torch.Tensor,
    *,
    use_cache: bool,
    max_new_tokens: int,
    repeats: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    latencies: list[float] = []
    generated_counts: list[int] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for run_index in range(repeats):
        generator = torch.Generator(device=device).manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        output = generate_tokens(
            model,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=None,
            temperature=0,
            generator=generator,
            use_cache=use_cache,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latencies.append(time.perf_counter() - started)
        generated_counts.append(output.shape[1] - prompt_ids.shape[1])

    median_latency = statistics.median(latencies)
    median_tokens = statistics.median(generated_counts)
    return {
        "use_kv_cache": use_cache,
        "runs": repeats,
        "generated_tokens_per_run": generated_counts,
        "latency_seconds": {
            "median": median_latency,
            "min": min(latencies),
            "max": max(latencies),
        },
        "tokens_per_second": median_tokens / median_latency if median_latency else None,
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "peak_cuda_reserved_bytes": (
            torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("tokenizer")
    parser.add_argument("output", help="JSON report destination")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--model-config", default="configs/medium.yaml")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or args.repeats <= 0:
        parser.error("--max-new-tokens and --repeats must be positive")

    config = GPTConfig.from_yaml(args.model_config)
    tokenizer = BytePairTokenizer.load(args.tokenizer)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("tokenizer vocabulary size does not match model configuration")
    checkpoint = _load_checkpoint(args.checkpoint, config)
    model = GPTModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model.to(device).eval()
    prompt_tokens = tokenizer.encode(args.prompt)
    prompt_tokens = prompt_tokens[-min(config.context_length - 1, len(prompt_tokens)):]
    if not prompt_tokens:
        prompt_tokens = [tokenizer.special_to_id["<bos>"]]
    prompt_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)

    # Warm both paths once so initialization and one-time device setup do not
    # dominate the reported timings.
    for cached in (False, True):
        generate_tokens(
            model,
            prompt_ids,
            max_new_tokens=min(args.max_new_tokens, 2),
            temperature=0,
            use_cache=cached,
        )
    results = [
        _benchmark_mode(
            model,
            prompt_ids,
            use_cache=cached,
            max_new_tokens=args.max_new_tokens,
            repeats=args.repeats,
            seed=args.seed,
            device=device,
        )
        for cached in (False, True)
    ]

    parameter_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )
    max_generated = min(args.max_new_tokens, config.context_length - prompt_ids.shape[1])
    cached_sequence_length = prompt_ids.shape[1] + max(0, max_generated - 1)
    cache_bytes = (
        2
        * config.num_layers
        * config.num_heads
        * cached_sequence_length
        * (config.hidden_size // config.num_heads)
        * next(model.parameters()).element_size()
    )
    report = {
        "model": config.name,
        "model_config_path": args.model_config,
        "model_config": config.to_dict(),
        "checkpoint": str(args.checkpoint),
        "tokenizer": str(args.tokenizer),
        "device": str(device),
        "prompt": args.prompt,
        "prompt_tokens": prompt_ids.shape[1],
        "generation": {
            "max_new_tokens": args.max_new_tokens,
            "decoding": "greedy",
            "temperature": 0.0,
            "top_k": None,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
            "eos_stopping": False,
            "seed": args.seed,
            "warmup_runs_per_mode": 1,
        },
        "memory": {
            "model_parameter_bytes": parameter_bytes,
            "kv_cache_bytes_estimate": cache_bytes,
            "note": (
                "CUDA peak allocation is measured per mode. On CPU, allocator peak is unavailable; "
                "parameter and KV-cache tensor sizes are reported instead."
            ),
        },
        "results": results,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved benchmark to {destination}")


if __name__ == "__main__":
    main()
