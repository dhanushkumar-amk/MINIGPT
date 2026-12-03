"""Supervised fine-tuning runner for prepared MiniGPT chat examples."""

from __future__ import annotations

import argparse
import json
import math
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data.sft_dataset import InstructionSFTDataset, collate_sft_batch
from inference.generation import generate_text
from model import GPTConfig, GPTModel
from tokenizer.bpe import BytePairTokenizer
from training.checkpoint import save_checkpoint
from training.experiment_tracking import create_experiment_id, write_experiment_record
from training.lora import apply_lora, parameter_counts, save_lora_adapter
from training.optimization import create_adamw, create_warmup_cosine_scheduler
from training.trainer import MetricsLogger, Trainer, metrics_as_dicts


def _load_prepared_records(path: str | Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid prepared SFT JSONL at line {line_number}: {error.msg}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected a prepared SFT object at line {line_number}")
            if not isinstance(record.get("prompt"), str) or not isinstance(
                record.get("response"), str
            ):
                raise ValueError(
                    f"Prepared SFT record at line {line_number} needs prompt and response"
                )
            records.append(record)
    if len(records) < 2:
        raise ValueError("SFT needs at least two examples for train/validation splits")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Prepared chat-format JSONL file")
    parser.add_argument(
        "--validation-dataset",
        default=None,
        help="Optional separate prepared JSONL validation split",
    )
    parser.add_argument("tokenizer", help="Saved BPE tokenizer JSON")
    parser.add_argument("pretrained_checkpoint", help="Pretrained model checkpoint")
    parser.add_argument("--model-config", default="configs/medium.yaml")
    parser.add_argument("--sft-config", default="configs/sft.yaml")
    parser.add_argument("--output-dir", default="experiments/sft_run")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lora-rank", type=int, default=None, help="Enable LoRA with this rank")
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--experiment-id", default=None, help="Override the generated unique run ID")
    args = parser.parse_args()

    with Path(args.sft_config).open("r", encoding="utf-8-sig") as stream:
        sft_config = yaml.safe_load(stream)["sft"]
    seed = int(sft_config.get("seed", 42))
    torch.set_num_threads(int(sft_config.get('cpu_threads', 4)))
    if torch.cuda.is_available() and 'gpu_memory_fraction' in sft_config:
        torch.cuda.set_per_process_memory_fraction(float(sft_config['gpu_memory_fraction']))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    records = _load_prepared_records(args.dataset)
    random.Random(seed).shuffle(records)
    if args.validation_dataset:
        train_records = records
        validation_records = _load_prepared_records(args.validation_dataset)
        validation_fraction = None
        split_method = "explicit train and validation JSONL files"
    else:
        validation_fraction = float(sft_config.get("validation_fraction", 0.2))
        if not 0.0 < validation_fraction < 1.0:
            parser.error("validation_fraction must be between zero and one")
        validation_count = max(1, min(len(records) - 1, round(len(records) * validation_fraction)))
        validation_records = records[:validation_count]
        train_records = records[validation_count:]
        split_method = "seeded shuffle with validation_fraction"

    tokenizer = BytePairTokenizer.load(args.tokenizer)
    config = GPTConfig.from_yaml(args.model_config)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("tokenizer vocabulary size does not match model configuration")

    try:
        pretrained = torch.load(
            args.pretrained_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        pretrained = torch.load(args.pretrained_checkpoint, map_location="cpu")
    saved_config = pretrained.get("model_config")
    if saved_config is not None and not config.matches_saved_dict(saved_config):
        raise ValueError("pretrained checkpoint model configuration does not match")

    model = GPTModel(config)
    model.load_state_dict(pretrained["model_state_dict"])
    if args.lora_rank is not None:
        apply_lora(
            model,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )
    train_data = InstructionSFTDataset(
        train_records,
        tokenizer,
        context_length=config.context_length,
    )
    validation_data = InstructionSFTDataset(
        validation_records,
        tokenizer,
        context_length=config.context_length,
    )
    pad_id = tokenizer.special_to_id["<pad>"]
    collate = partial(collate_sft_batch, pad_id=pad_id)
    batch_size = int(sft_config.get("batch_size", 2))
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    epochs = int(sft_config.get("epochs", 3))
    if epochs <= 0 or batch_size <= 0:
        parser.error("epochs and batch_size must be positive")
    device = str(sft_config.get("device", "auto"))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    counts = parameter_counts(model)
    optimizer = create_adamw(
        model,
        learning_rate=float(sft_config.get("learning_rate", 3e-5)),
        weight_decay=float(sft_config.get("weight_decay", 0.01)),
    )
    accumulation_steps = int(sft_config.get("gradient_accumulation_steps", 1))
    micro_batches_per_epoch = min(len(train_loader), args.max_steps or len(train_loader))
    total_updates = max(
        1,
        math.ceil(micro_batches_per_epoch / accumulation_steps) * epochs,
    )
    warmup_steps = min(int(sft_config.get("warmup_steps", 0)), total_updates - 1)
    scheduler = create_warmup_cosine_scheduler(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_updates,
        min_learning_rate=float(sft_config.get("min_learning_rate", 0.0)),
    )
    trainer = Trainer(
        model,
        optimizer,
        scheduler=scheduler,
        max_grad_norm=float(sft_config.get("max_grad_norm", 1.0)),
        gradient_accumulation_steps=accumulation_steps,
        precision=str(sft_config.get("precision", "auto")),
        device=device,
        thermal_config={**sft_config['thermal'], 'log_path': str(Path(args.output_dir)/'thermal.jsonl')} if sft_config.get('thermal') else None,
    )

    output_dir = Path(args.output_dir)
    if (output_dir / "run.json").exists():
        parser.error(
            f"{output_dir} already contains a completed run; choose a new --output-dir "
            "to preserve both experiment records"
        )
    experiment_id = args.experiment_id or create_experiment_id()
    logger = MetricsLogger(output_dir / "metrics.jsonl", output_dir / "metrics.csv")
    def save_best(epoch: int, loss: float) -> None:
        save_checkpoint(
            output_dir / 'best_checkpoint.pt', model=model, optimizer=optimizer,
            scheduler=scheduler, scaler=trainer.scaler, epoch=epoch,
            global_step=trainer.global_step, micro_batches=0, in_epoch=False,
            model_config=config.to_dict(), extra={'validation_loss': loss},
        )
    history = trainer.fit(
        train_loader,
        validation_loader,
        epochs=epochs,
        max_steps_per_epoch=args.max_steps,
        logger=logger,
        early_stopping_patience=sft_config.get('early_stopping_patience'),
        early_stopping_min_delta=float(sft_config.get('early_stopping_min_delta', 0.0)),
        best_checkpoint_callback=save_best,
    )
    if args.lora_rank is not None:
        checkpoint_path = output_dir / f"{config.name}_lora_adapter.pt"
        save_lora_adapter(
            checkpoint_path,
            model,
            base_checkpoint=args.pretrained_checkpoint,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            experiment_id=experiment_id,
        )
    else:
        checkpoint_path = output_dir / f"{config.name}_sft_checkpoint.pt"
        save_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=trainer.scaler,
            epoch=len(history),
            global_step=trainer.global_step,
            micro_batches=0,
            in_epoch=False,
            model_config=config.to_dict(),
            metrics=metrics_as_dicts(history),
            extra={
                "stage": "sft",
                "pretrained_checkpoint": args.pretrained_checkpoint,
                "experiment_id": experiment_id,
            },
        )
    sample_prompt = "<bos>\n<user>\nWrite a short story about a cat.\n<assistant>\n"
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
        **sft_config,
        "device": device,
        "precision": trainer.precision,
        "max_steps_per_epoch": args.max_steps,
    }
    dataset_settings = {
        "dataset_path": args.dataset,
        "tokenizer_path": args.tokenizer,
        "pretrained_checkpoint": args.pretrained_checkpoint,
        "seed": seed,
        "validation_dataset_path": args.validation_dataset,
        "split_method": split_method,
        "validation_fraction": validation_fraction,
        "training_examples": len(train_records),
        "validation_examples": len(validation_records),
    }
    run_info = {
        "experiment_id": experiment_id,
        "run_type": "sft",
        "output_dir": str(output_dir),
        "stage": "sft",
        "model": config.name,
        "model_config": config.to_dict(),
        "training_config": training_settings,
        "dataset_config": dataset_settings,
        "seed": seed,
        "training_examples": len(train_records),
        "validation_examples": len(validation_records),
        "prompt_loss_masking": True,
        "fine_tuning_method": "lora" if args.lora_rank is not None else "full_sft",
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha if args.lora_rank is not None else None,
        "parameter_counts": counts,
        "pretrained_checkpoint": args.pretrained_checkpoint,
        "metrics": metrics_as_dicts(history),
        "completed_epochs": len(history),
        "stopped_early": trainer.stopped_early,
        "best_epoch": trainer.best_epoch,
        "best_checkpoint": str(output_dir / 'best_checkpoint.pt'),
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
