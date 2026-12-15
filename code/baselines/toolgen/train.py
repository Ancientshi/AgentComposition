#!/usr/bin/env python3
"""Train the atomic ToolGen retriever using the pinned upstream conversation code."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


UPSTREAM_COMMIT = "6839374a255810efe69deea4056eec5c55e25802"


def build_prompt(tokenizer: Any, query: str) -> str:
    """Match the upstream FastChat llama-3 retrieval prompt, including one BOS."""
    if tokenizer.bos_token != "<|begin_of_text|>":
        raise ValueError("The ToolGen llama-3 prompt requires a Llama 3 tokenizer")
    return (
        tokenizer.bos_token
        + "<|start_header_id|>user<|end_header_id|>\n\n"
        + query.strip()
        + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def upstream_tokenizer(upstream_dir: Path):
    commit = subprocess.check_output(
        ["git", "-C", str(upstream_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError(f"Expected ToolGen commit {UPSTREAM_COMMIT}, found {commit}")
    dirty = subprocess.check_output(
        [
            "git",
            "-C",
            str(upstream_dir),
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            "training/prompts",
        ],
        text=True,
    )
    if dirty:
        raise ValueError("The pinned upstream conversation files have local modifications")
    training_dir = upstream_dir / "training"
    sys.path.insert(0, str(training_dir))
    module = importlib.import_module("prompts.utils")
    if Path(module.__file__).resolve() != training_dir / "prompts/utils.py":
        raise ImportError("Another prompts package shadowed ToolGen's pinned conversation code")
    files = ["training/prompts/utils.py", "training/prompts/conversations.py"]
    hashes = {name: sha256(upstream_dir / name) for name in files}
    return module.tokenize_conversation, hashes


class TrainingDataset:
    def __init__(self, examples: list[dict[str, Any]]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.examples[index]


def prepare_examples(
    path: Path, tokenizer: Any, tokenize_conversation: Any, atomic_tokens: set[str], max_length: int
):
    examples = []
    counts = {
        "rows": 0,
        "kept_rows": 0,
        "truncated_rows": 0,
        "rejected_lost_supervision": 0,
        "max_untruncated_tokens": 0,
    }
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        messages = [dict(message) for message in row["messages"]]
        if [message.get("role") for message in messages] != ["user", "assistant"]:
            raise ValueError(f"{path}:{line_number} requires one user/assistant pair")
        if not isinstance(messages[0].get("content"), str) or not messages[0]["content"].strip():
            raise ValueError(f"{path}:{line_number} has an empty user message")
        if messages[1].get("content") not in atomic_tokens:
            raise ValueError(f"{path}:{line_number} target is not a catalog atomic token")
        messages[0]["loss"] = False
        messages[1]["loss"] = True
        encoded = tokenize_conversation(messages, tokenizer, "llama-3", sys.maxsize)
        encoded = {key: value.squeeze(0) for key, value in encoded.items()}
        labels = encoded["labels"]
        counts["rows"] += 1
        counts["max_untruncated_tokens"] = max(counts["max_untruncated_tokens"], len(labels))
        if len(labels) > max_length:
            counts["truncated_rows"] += 1
            if (labels[max_length:] != -100).any().item():
                counts["rejected_lost_supervision"] += 1
                continue
        encoded = {key: value[:max_length] for key, value in encoded.items()}
        supervised = encoded["labels"][encoded["labels"] != -100].tolist()
        expected = tokenizer(messages[1]["content"] + "<|eot_id|>", add_special_tokens=False)[
            "input_ids"
        ]
        if supervised != expected or len(supervised) != 2:
            raise ValueError(f"{path}:{line_number} must supervise an atomic token and turn end")
        examples.append(encoded)
        counts["kept_rows"] += 1
    if not examples:
        raise ValueError(f"No usable training examples remain in {path}. Counts: {counts}")
    return TrainingDataset(examples), counts


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--upstream-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=["memorization", "retrieval"], required=True)
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--grad-accum", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--save-total-limit", type=int)
    parser.add_argument("--deepspeed", type=Path)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 8 if args.stage == "memorization" else 1
    if min(args.batch_size, args.grad_accum, args.max_length, args.save_steps) < 1 or args.epochs <= 0:
        parser.error("Batch size, accumulation, length, save steps, and epochs must be positive")
    if args.learning_rate <= 0 or not 0 <= args.warmup_ratio <= 1:
        parser.error("Learning rate must be positive and warmup ratio must be in [0, 1]")
    if args.save_total_limit is not None and args.save_total_limit < 1:
        parser.error("Checkpoint retention must be positive")
    args.data_dir = args.data_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.upstream_dir = args.upstream_dir.expanduser().resolve()
    if args.deepspeed:
        args.deepspeed = args.deepspeed.expanduser().resolve()
        if not args.deepspeed.is_file():
            parser.error("The DeepSpeed configuration file does not exist")
    if args.resume_from_checkpoint:
        args.resume_from_checkpoint = args.resume_from_checkpoint.expanduser().resolve()
    return args


def main():
    args = parse_args()
    import torch
    import transformers
    from torch.nn.utils.rnn import pad_sequence
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed
    from transformers.integrations import is_deepspeed_zero3_enabled

    set_seed(args.seed)
    catalog_path = args.data_dir / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    required = {"canonical_id", "output_token", "atomic_token", "init_text", "documentation"}
    if not isinstance(catalog, list) or not catalog:
        raise ValueError("catalog.json must be a nonempty list")
    if any(not isinstance(row, dict) or not required.issubset(row) for row in catalog):
        raise ValueError("catalog.json must contain the prepared resource records")
    if any(not isinstance(row[key], str) for row in catalog for key in required):
        raise ValueError("Catalog resource fields must be strings")
    atomic_tokens = [row["atomic_token"] for row in catalog]
    if len(set(atomic_tokens)) != len(catalog) or len({row["canonical_id"] for row in catalog}) != len(
        catalog
    ):
        raise ValueError("Catalog atomic tokens and canonical IDs must be unique")
    source_file = "memorization.jsonl" if args.stage == "memorization" else "retrieval_train.jsonl"
    data_path = args.data_dir / source_file
    tokenize_conversation, upstream_hashes = upstream_tokenizer(args.upstream_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=args.local_files_only)
    if tokenizer.bos_token != "<|begin_of_text|>" or tokenizer.eos_token_id is None:
        raise ValueError("The official llama-3 template requires a Llama 3 tokenizer with BOS and EOS")
    turn_end_ids = tokenizer("<|eot_id|>", add_special_tokens=False)["input_ids"]
    if turn_end_ids != [128009]:
        raise ValueError("The official Llama 3 turn-end ID must be 128009")
    original_vocab_size = len(tokenizer)
    initialization_ids = []
    if args.stage == "memorization":
        for resource in catalog:
            ids = tokenizer(resource["init_text"], add_special_tokens=False)["input_ids"]
            if not ids or max(ids) >= original_vocab_size:
                raise ValueError(
                    f"Invalid original-vocabulary initialization for {resource['canonical_id']}"
                )
            initialization_ids.append(ids)
        if tokenizer.add_tokens(atomic_tokens, special_tokens=False) != len(catalog):
            raise ValueError("The base tokenizer already contains at least one catalog atomic token")
    else:
        previous_path = Path(args.base_model) / "training_provenance.json"
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        if previous.get("stage") != "memorization" or previous.get("status") != "completed":
            raise ValueError("Retrieval must start from a completed memorization checkpoint")
        if previous.get("catalog_sha256") != sha256(catalog_path):
            raise ValueError("The resource catalog changed after memorization")
        original_vocab_size = previous["original_vocab_size"]
    token_ids = [tokenizer(token, add_special_tokens=False)["input_ids"] for token in atomic_tokens]
    if any(len(ids) != 1 or ids[0] < original_vocab_size for ids in token_ids):
        raise ValueError("Every resource must have one added atomic token")
    tokenizer.pad_token = tokenizer.eos_token
    dataset, counts = prepare_examples(
        data_path, tokenizer, tokenize_conversation, set(atomic_tokens), args.max_length
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        bf16=args.bf16,
        optim="adamw_torch",
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        deepspeed=str(args.deepspeed) if args.deepspeed else None,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=1,
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
    )
    provenance = {
        "stage": args.stage,
        "base_model": args.base_model,
        "catalog_sha256": sha256(catalog_path),
        "training_data_sha256": sha256(data_path),
        "trainer_sha256": sha256(Path(__file__)),
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_source_sha256": upstream_hashes,
        "original_vocab_size": original_vocab_size,
        "resource_count": len(catalog),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "training_arguments": training_args.to_dict(),
        "training_settings": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "global_batch_size": args.batch_size * args.grad_accum * training_args.world_size,
            "learning_rate": args.learning_rate,
            "warmup_ratio": args.warmup_ratio,
            "max_length": args.max_length,
            "seed": args.seed,
            "bf16": args.bf16,
            "gradient_checkpointing": args.gradient_checkpointing,
            "deepspeed_sha256": sha256(args.deepspeed) if args.deepspeed else None,
            "save_steps": args.save_steps,
            "save_total_limit": args.save_total_limit,
        },
        "data_validation": counts,
        "prompt_behavior": "Pinned upstream training utility emits two BOS tokens. Official retrieval inference emits one BOS.",
        "supervision": "Causal cross entropy on the assistant atomic token and eot_id only. All model parameters train.",
        "truncation_policy": "Reject rows when right truncation would remove any supervised token.",
    }
    if args.resume_from_checkpoint:
        checkpoint = args.resume_from_checkpoint.expanduser().resolve()
        if not checkpoint.is_dir() or args.output_dir not in checkpoint.parents:
            raise ValueError("Resume requires an explicit checkpoint inside this output directory")
        saved = json.loads((args.output_dir / "training_provenance.json").read_text(encoding="utf-8"))
        comparison_keys = [
            "stage",
            "base_model",
            "catalog_sha256",
            "training_data_sha256",
            "trainer_sha256",
            "upstream_commit",
            "upstream_source_sha256",
            "training_settings",
        ]
        if any(saved.get(key) != provenance.get(key) for key in comparison_keys):
            raise ValueError("Resume data, code, or training settings changed")
    elif training_args.should_save and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(
            "Output directory is nonempty. Choose a fresh directory or explicitly resume a checkpoint"
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        local_files_only=args.local_files_only,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
    )
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError("Requested training length exceeds the base model context window")
    model.config.use_cache = False
    model.requires_grad_(True)
    if args.stage == "memorization":
        resizing = inspect.signature(model.resize_token_embeddings).parameters.get("mean_resizing")
        provenance["resize_mean_resizing_default"] = resizing.default if resizing else "not present"
        provenance["output_embedding_initialization"] = (
            "Added lm_head rows use explicit random initialization as a legacy-style choice. Modern mean_resizing is disabled. Upstream requirements do not pin the original Transformers version."
        )
        resize_options = {"mean_resizing": False} if resizing else {}
        model.resize_token_embeddings(len(tokenizer), **resize_options)
        weight = model.get_input_embeddings().weight
        from contextlib import nullcontext

        gather = nullcontext()
        if is_deepspeed_zero3_enabled():
            import deepspeed

            gather = deepspeed.zero.GatheredParameters([weight], modifier_rank=0)
        with gather, torch.no_grad():
            for ids, atom_id in zip(initialization_ids, token_ids):
                indices = torch.tensor(ids, device=weight.device)
                weight[atom_id[0]].copy_(weight[indices].mean(dim=0))
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        raise ValueError("Model embedding vocabulary does not match the tokenizer")

    def collate(instances):
        return {
            "input_ids": pad_sequence(
                [item["input_ids"] for item in instances],
                batch_first=True,
                padding_value=tokenizer.pad_token_id,
            ),
            "attention_mask": pad_sequence(
                [item["attention_mask"] for item in instances], batch_first=True, padding_value=0
            ),
            "labels": pad_sequence(
                [item["labels"] for item in instances], batch_first=True, padding_value=-100
            ),
        }

    trainer = Trainer(model=model, args=training_args, train_dataset=dataset, data_collator=collate)
    if trainer.is_world_process_zero():
        args.output_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(args.output_dir)
        mapping = [dict(resource, token_id=ids[0]) for resource, ids in zip(catalog, token_ids)]
        write_json(args.output_dir / "catalog.json", catalog)
        write_json(args.output_dir / "resource_token_mapping.json", mapping)
        provenance["status"] = "prepared"
        write_json(args.output_dir / "training_provenance.json", provenance)
        print(json.dumps({"stage": args.stage, "data_validation": counts}, indent=2), flush=True)
    trainer.train(
        resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None
    )
    trainer.save_model(args.output_dir)
    trainer.save_state()
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir)
        provenance["status"] = "completed"
        write_json(args.output_dir / "training_provenance.json", provenance)


if __name__ == "__main__":
    main()
