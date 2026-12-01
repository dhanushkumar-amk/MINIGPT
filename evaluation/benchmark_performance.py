"""Benchmark training and generation throughput on the same MiniGPT model."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data.dataset import NextTokenDataset
from evaluation.benchmark_generation import _benchmark_mode
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.optimization import create_adamw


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


def _training_benchmark(
    model: GPTModel,
    loader: DataLoader,
    *,
    steps: int,
    learning_rate: float,
    device: torch.device,
) -> dict[str, Any]:
    optimizer = create_adamw(model, learning_rate=learning_rate, weight_decay=0.1)
    iterator = iter(loader)

    def next_batch():
        nonlocal iterator
        try:
            return next(iterator)
        except StopIteration:
            iterator = iter(loader)
            return next(iterator)

    def update() -> int:
        inputs, targets = next_batch()
        inputs = inputs.to(device, dtype=torch.long)
        targets = targets.to(device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        loss.backward()
        optimizer.step()
        return int(targets.numel())

    model.train()
    update()  # Warm-up also initializes AdamW's state tensors.
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    token_count = 0
    started = time.perf_counter()
    for _ in range(steps):
        token_count += update()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    return {
        "steps": steps,
        "warmup_steps": 1,
        "tokens_processed": token_count,
        "duration_seconds": elapsed,
        "seconds_per_step": elapsed / steps,
        "tokens_per_second": token_count / elapsed if elapsed else None,
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "peak_cuda_reserved_bytes": (
            torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        ),
        "precision": "fp32",
        "optimizer": "AdamW",
        "learning_rate": learning_rate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("train_token_stream", help="Binary stream created by data.prepare_token_stream")
    parser.add_argument("tokenizer")
    parser.add_argument("output", help="JSON report path; sibling CSV is also written")
    parser.add_argument("--model-config", default="configs/medium.yaml")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--train-steps", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--inference-repeats", type=int, default=5)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if min(args.batch_size, args.train_steps, args.max_new_tokens, args.inference_repeats) <= 0:
        parser.error("batch size, steps, generation length, and repeats must be positive")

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
    model.to(device)

    dataset = NextTokenDataset(
        args.train_token_stream,
        config.context_length,
        dtype=np.uint16 if tokenizer.vocab_size <= 2**16 else np.uint32,
    )
    if len(dataset) == 0:
        raise ValueError("training token stream is too short for one context window")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
    training = _training_benchmark(
        model,
        loader,
        steps=args.train_steps,
        learning_rate=args.learning_rate,
        device=device,
    )

    model.eval()
    prompt_ids_list = tokenizer.encode(args.prompt)
    prompt_ids_list = prompt_ids_list[-min(config.context_length - 1, len(prompt_ids_list)):]
    if not prompt_ids_list:
        prompt_ids_list = [tokenizer.special_to_id["<bos>"]]
    prompt_ids = torch.tensor([prompt_ids_list], dtype=torch.long, device=device)
    for cached in (False, True):
        _benchmark_mode(
            model, prompt_ids, use_cache=cached,
            max_new_tokens=min(args.max_new_tokens, 2), repeats=1,
            seed=args.seed, device=device,
        )
    inference = [
        _benchmark_mode(
            model,
            prompt_ids,
            use_cache=cached,
            max_new_tokens=args.max_new_tokens,
            repeats=args.inference_repeats,
            seed=args.seed,
            device=device,
        )
        for cached in (False, True)
    ]

    parameter_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )
    cache_tokens = min(args.max_new_tokens, config.context_length - prompt_ids.shape[1])
    cache_bytes = (
        2 * config.num_layers * config.num_heads
        * (prompt_ids.shape[1] + max(0, cache_tokens - 1))
        * (config.hidden_size // config.num_heads)
        * next(model.parameters()).element_size()
    )
    report = {
        "model": config.name,
        "model_config_path": args.model_config,
        "model_config": config.to_dict(),
        "checkpoint": str(args.checkpoint),
        "tokenizer": str(args.tokenizer),
        "training_data": str(args.train_token_stream),
        "device": str(device),
        "training": {
            **training,
            "batch_size": args.batch_size,
            "sequence_length": config.context_length,
        },
        "inference": {
            "prompt": args.prompt,
            "prompt_tokens": prompt_ids.shape[1],
            "max_new_tokens": args.max_new_tokens,
            "decoding": "greedy",
            "temperature": 0.0,
            "eos_stopping": False,
            "repeats": args.inference_repeats,
            "results": inference,
        },
        "memory": {
            "peak_cuda_memory_measured": device.type == "cuda",
            "model_parameter_bytes": parameter_bytes,
            "kv_cache_bytes_estimate": cache_bytes,
            "cpu_note": (
                "CUDA memory metrics are null on CPU; parameter/cache tensor sizes are exact, "
                "but CPU allocator peak is not measured."
            ) if device.type == "cpu" else None,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    rows = [{"benchmark": "training", **training}]
    rows.extend({"benchmark": "inference", **result} for result in inference)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2))
    print(f"Saved JSON report to {output}")
    print(f"Saved CSV results to {csv_path}")


if __name__ == "__main__":
    main()
