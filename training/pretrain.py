"""Run a small reproducible MiniGPT pretraining session."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import DatasetDict, load_from_disk

from data.dataset import NextTokenDataset, create_dataloader, write_token_stream
from inference.generation import generate_text
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.checkpoint import load_checkpoint, save_checkpoint
from training.experiment_tracking import create_experiment_id, write_experiment_record
from training.optimization import create_adamw, create_warmup_cosine_scheduler
from training.trainer import MetricsLogger, Trainer, metrics_as_dicts


def _sample_split(dataset, count: int, *, seed: int) -> list[str]:
    selected_count = min(len(dataset), count)
    indices = random.Random(seed).sample(range(len(dataset)), selected_count)
    return dataset.select(indices)["text"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Prepared DatasetDict directory")
    parser.add_argument("tokenizer", help="Saved BPE tokenizer JSON")
    parser.add_argument("--model-config", default="configs/debug.yaml")
    parser.add_argument("--training-config", default="configs/training.yaml")
    parser.add_argument("--output-dir", default="experiments/debug_run")
    parser.add_argument("--train-documents", type=int, default=128)
    parser.add_argument("--validation-documents", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument(
        "--initialize-from",
        default=None,
        help="Initialize model weights only from a checkpoint, with a fresh optimizer and schedule",
    )
    parser.add_argument("--experiment-id", default=None, help="Override the generated unique run ID")
    args = parser.parse_args()
    if min(args.train_documents, args.validation_documents, args.max_steps) <= 0:
        parser.error("document counts and max-steps must be positive")
    if args.resume_from and args.initialize_from:
        parser.error("use only one of --resume-from or --initialize-from")

    with Path(args.training_config).open("r", encoding="utf-8-sig") as stream:
        training_config = yaml.safe_load(stream)["training"]
    seed = args.seed
    torch.set_num_threads(int(training_config.get('cpu_threads', 4)))
    if torch.cuda.is_available() and 'gpu_memory_fraction' in training_config:
        torch.cuda.set_per_process_memory_fraction(float(training_config['gpu_memory_fraction']))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    saved_dataset = load_from_disk(args.dataset)
    if not isinstance(saved_dataset, DatasetDict):
        raise ValueError("dataset must contain named train/validation splits")
    if "train" not in saved_dataset or "validation" not in saved_dataset:
        raise ValueError("dataset must contain both train and validation splits")

    tokenizer = BytePairTokenizer.load(args.tokenizer)
    config = GPTConfig.from_yaml(args.model_config)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError(
            f"tokenizer vocabulary ({tokenizer.vocab_size}) does not match model "
            f"vocabulary ({config.vocab_size})"
        )

    output_dir = Path(args.output_dir)
    if (output_dir / "run.json").exists() and not args.resume_from:
        parser.error(
            f"{output_dir} already contains a completed run; choose a new --output-dir "
            "to preserve both experiment records"
        )
    token_dir = output_dir / "tokens"
    token_dir.mkdir(parents=True, exist_ok=True)
    train_texts = _sample_split(saved_dataset["train"], args.train_documents, seed=seed)
    validation_texts = _sample_split(
        saved_dataset["validation"],
        args.validation_documents,
        seed=seed + 1,
    )
    train_token_path = token_dir / "train.bin"
    validation_token_path = token_dir / "validation.bin"
    train_token_count = write_token_stream(train_texts, tokenizer, train_token_path)
    validation_token_count = write_token_stream(
        validation_texts, tokenizer, validation_token_path
    )

    train_data = NextTokenDataset(
        train_token_path,
        config.context_length,
        dtype=np.uint16 if tokenizer.vocab_size <= 2**16 else np.uint32,
    )
    validation_data = NextTokenDataset(
        validation_token_path,
        config.context_length,
        dtype=np.uint16 if tokenizer.vocab_size <= 2**16 else np.uint32,
    )
    batch_size = int(training_config.get("micro_batch_size", 2))
    train_loader = create_dataloader(
        train_data,
        batch_size=batch_size,
        # Fixed order lets a resumed run skip the batches already completed.
        shuffle=False,
        drop_last=False,
    )
    validation_loader = create_dataloader(
        validation_data,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    model = GPTModel(config)
    initialization_metadata = None
    if args.initialize_from:
        try:
            initialization_metadata = torch.load(
                args.initialize_from,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            initialization_metadata = torch.load(args.initialize_from, map_location="cpu")
        if not isinstance(initialization_metadata, dict) or "model_state_dict" not in initialization_metadata:
            raise ValueError("initialization checkpoint must contain model_state_dict")
        initialized_config = initialization_metadata.get("model_config")
        if initialized_config is not None and not config.matches_saved_dict(initialized_config):
            raise ValueError("initialization checkpoint model configuration does not match")
        model.load_state_dict(initialization_metadata["model_state_dict"])
    optimizer = create_adamw(
        model,
        learning_rate=float(training_config.get("learning_rate", 3e-4)),
        weight_decay=float(training_config.get("weight_decay", 0.1)),
    )
    accumulation_steps = int(training_config.get("gradient_accumulation_steps", 1))
    optimizer_updates = max(1, math.ceil(min(len(train_loader), args.max_steps) / accumulation_steps))
    warmup_steps = min(int(training_config.get("warmup_steps", 0)), optimizer_updates - 1)
    scheduler = create_warmup_cosine_scheduler(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=optimizer_updates,
        min_learning_rate=float(training_config.get("min_learning_rate", 0.0)),
    )
    trainer = Trainer(
        model,
        optimizer,
        scheduler=scheduler,
        max_grad_norm=float(training_config.get("max_grad_norm", 1.0)),
        gradient_accumulation_steps=accumulation_steps,
        precision=str(training_config.get("precision", "auto")),
        device=str(training_config.get("device", "auto")),
        thermal_config={**training_config['thermal'], 'log_path': str(output_dir/'thermal.jsonl')} if training_config.get('thermal') else None,
    )
    checkpoint_path = output_dir / f"{config.name}_checkpoint.pt"
    checkpoint_interval = (
        args.checkpoint_interval
        if args.checkpoint_interval is not None
        else int(training_config.get("checkpoint_interval", 500))
    )
    if checkpoint_interval <= 0:
        parser.error("--checkpoint-interval must be positive")

    resume_micro_batches = 0
    resume_metadata = None
    if args.resume_from:
        resume_metadata = load_checkpoint(
            args.resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=trainer.scaler,
            map_location=trainer.device,
        )
        saved_config = resume_metadata.get("model_config")
        if saved_config is not None and not config.matches_saved_dict(saved_config):
            raise ValueError("checkpoint model configuration does not match the selected config")
        trainer.global_step = resume_metadata["global_step"]
        saved_budget = resume_metadata.get('extra', {}).get('max_steps')
        if saved_budget is not None and saved_budget != args.max_steps:
            raise ValueError('Exact resumption requires the original --max-steps schedule budget; use --initialize-from for a new schedule')
        if resume_metadata["in_epoch"]:
            resume_micro_batches = resume_metadata["micro_batches"]
            if resume_micro_batches >= args.max_steps:
                parser.error(
                    "checkpoint already reached --max-steps; increase --max-steps "
                    "to continue farther into the epoch"
                )
    experiment_id = (
        args.experiment_id
        or (resume_metadata or {}).get("extra", {}).get("experiment_id")
        or create_experiment_id()
    )
    steps_this_session = args.max_steps - resume_micro_batches

    def checkpoint_on_update(epoch: int, global_step: int, micro_batches: int) -> None:
        if global_step == 0 or global_step % checkpoint_interval:
            return
        save_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=trainer.scaler,
            epoch=epoch,
            global_step=global_step,
            micro_batches=micro_batches,
            in_epoch=True,
            model_config=config.to_dict(),
            extra={
                "checkpoint_interval": checkpoint_interval,
                "max_steps": args.max_steps,
                "experiment_id": experiment_id,
                "initialized_from": args.initialize_from,
            },
        )

    logger = MetricsLogger(output_dir / "metrics.jsonl", output_dir / "metrics.csv")
    history = trainer.fit(
        train_loader,
        validation_loader,
        epochs=1,
        max_steps_per_epoch=steps_this_session,
        logger=logger,
        resume_micro_batches=resume_micro_batches,
        checkpoint_callback=checkpoint_on_update,
    )

    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=trainer.scaler,
        epoch=1,
        global_step=trainer.global_step,
        micro_batches=0,
        in_epoch=False,
        model_config=config.to_dict(),
        metrics=metrics_as_dicts(history),
        extra={
            "checkpoint_interval": checkpoint_interval,
            "max_steps": args.max_steps,
            "experiment_id": experiment_id,
            "initialized_from": args.initialize_from,
        },
    )
    sample_prompt = "Once upon a time"
    sample_max_new_tokens = min(32, max(1, config.context_length - 1))
    sample_generation = generate_text(
        model,
        tokenizer,
        sample_prompt,
        max_new_tokens=sample_max_new_tokens,
        temperature=0.0,
        use_cache=True,
    )
    sample_path = output_dir / "samples.json"
    sample_path.write_text(
        json.dumps(
            {
                "experiment_id": experiment_id,
                "prompt": sample_prompt,
                "generation": sample_generation,
                "settings": {
                    "method": "greedy",
                    "temperature": 0.0,
                    "max_new_tokens": sample_max_new_tokens,
                    "kv_cache": True,
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    training_settings = {
        **training_config,
        "seed": seed,
        "device": str(trainer.device),
        "precision": trainer.precision,
        "max_steps": args.max_steps,
    }
    dataset_settings = {
        "dataset_path": args.dataset,
        "train_split": "train",
        "validation_split": "validation",
        "tokenizer_path": args.tokenizer,
        "seed": seed,
        "train_documents_requested": args.train_documents,
        "train_documents_used": len(train_texts),
        "validation_documents_requested": args.validation_documents,
        "validation_documents_used": len(validation_texts),
        "train_token_ids": train_token_count,
        "validation_token_ids": validation_token_count,
        "train_token_stream": str(train_token_path),
        "validation_token_stream": str(validation_token_path),
    }
    run_info = {
        "experiment_id": experiment_id,
        "run_type": "pretraining",
        "output_dir": str(output_dir),
        "model": config.name,
        "model_config": config.to_dict(),
        "training_config": training_settings,
        "dataset_config": dataset_settings,
        "seed": seed,
        "train_documents": len(train_texts),
        "validation_documents": len(validation_texts),
        "training_micro_batches": min(len(train_loader), args.max_steps),
        "optimizer_updates": optimizer_updates,
        "resumed_from": args.resume_from,
        "initialized_from": args.initialize_from,
        "resumed_micro_batches": resume_micro_batches,
        "parameters": model.count_parameters(),
        "metrics": metrics_as_dicts(history),
        "checkpoint": str(checkpoint_path),
        "sample_generation": str(sample_path),
    }
    write_experiment_record(
        output_dir,
        run_info=run_info,
        model_config=config.to_dict(),
        training_config=training_settings,
        dataset_config=dataset_settings,
    )
    print(json.dumps(run_info, indent=2))


if __name__ == "__main__":
    main()
