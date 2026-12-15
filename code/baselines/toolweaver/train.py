#!/usr/bin/env python3
"""Two-stage ToolWeaver generative alignment for configuration recommendation.

alignment: pristine Llama3 learns query -> one tool's hierarchical code.
bundle: alignment checkpoint learns query -> complete ordered tool bundle.
Only assistant codes and the final EOT are supervised. This second stage is an
explicit task adaptation, not a reproduction of original tool-use trajectories.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from lm_checkpoint import initialize_code_rows, load_causal_checkpoint

from common import (
    END_ID,
    PROMPT_POLICY,
    UPSTREAM_COMMIT,
    VERSION,
    build_prompt,
    code_token,
    read_rows,
    sha,
    validate_codes,
    write_json,
    verify_checkpoint_manifest,
    write_checkpoint_manifest,
)


def prepare_examples(path, tokenizer, code_ids, code_length, max_length):
    examples = []
    longest = 0
    for number, row in enumerate(read_rows(path), 1):
        target = row["code_tokens"]
        if not target or len(target) != row["tool_count"] * code_length:
            raise ValueError(f"{path}:{number}: missing complete tool codes")
        if any(token not in code_ids for token in target):
            raise ValueError(f"{path}:{number}: unknown code token")
        prompt = tokenizer(build_prompt(tokenizer, row["query"]), add_special_tokens=False)["input_ids"]
        assistant = [code_ids[token] for token in target] + [END_ID]
        full = tokenizer("".join(target) + "<|eot_id|>", add_special_tokens=False)["input_ids"]
        if assistant != full:
            raise ValueError("Concatenated hierarchical codes no longer tokenize reversibly")
        ids = prompt + assistant
        longest = max(longest, len(ids))
        if len(ids) > max_length:
            raise ValueError(
                f"{path}:{number}: complete query+codes ({len(ids)}) exceed the declared {max_length} budget"
            )
        examples.append(
            {
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "labels": [-100] * len(prompt) + assistant,
            }
        )
    if not examples:
        raise ValueError("No usable generative alignment examples")
    return examples, {
        "rows": len(examples),
        "max_untruncated_tokens": longest,
        "supervised_tokens": sum(sum(label != -100 for label in row["labels"]) for row in examples),
        "truncated_rows": 0,
        "supervised_eot_tokens": len(examples),
    }


def run(args):
    args.lora = getattr(args, "lora", False)
    args.lora_r = getattr(args, "lora_r", 16)
    args.lora_alpha = getattr(args, "lora_alpha", 32)
    args.lora_dropout = getattr(args, "lora_dropout", 0.05)
    import torch
    import transformers
    from torch.nn.utils.rnn import pad_sequence
    from transformers import (
        AddedToken,
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    catalog_path = args.data_dir / "catalog.json"
    codes_path = args.data_dir / "tool_codes.json"
    catalog = json.loads(catalog_path.read_text())
    codes = json.loads(codes_path.read_text())
    validate_codes(codes, catalog)
    if codes["catalog_sha256"] != sha(catalog_path):
        raise ValueError("Catalog/code map provenance changed")
    data_path = args.data_dir / (
        "alignment_train.jsonl" if args.stage == "alignment" else "bundle_train.jsonl"
    )
    lm_meta = json.loads((args.data_dir / "lm_data_provenance.json").read_text())
    if lm_meta["tool_codes_sha256"] != sha(codes_path) or lm_meta[args.stage + "_train_sha256"] != sha(
        data_path
    ):
        raise ValueError("LM training data changed after preparation")
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.base_model), local_files_only=not args.allow_download
    )
    if tokenizer.bos_token != "<|begin_of_text|>" or tokenizer("<|eot_id|>", add_special_tokens=False)[
        "input_ids"
    ] != [END_ID]:
        raise ValueError("Require the original Llama3 BOS/EOT token conventions")
    tokens = [
        code_token(level, value)
        for level, size in enumerate(codes["codebook_sizes"])
        for value in range(size)
    ]
    vocabulary = tokenizer.get_vocab()
    original_vocab = min(
        [vocabulary[token] for token in tokens if token in vocabulary] or [len(tokenizer)]
    )
    checkpoint_vocab = len(tokenizer)
    parent_hash = None
    parent_path = args.base_model / "training_provenance.json"
    parent = json.loads(parent_path.read_text()) if parent_path.is_file() else {}
    memorized = args.stage == "alignment" and parent.get("stage") == "memorization"
    new_tokens = []
    if args.stage == "alignment":
        if memorized and parent.get("status") != "completed":
            raise ValueError("Require the completed ToolGen memory checkpoint")
        if parent.get("tool_codes_sha256") is not None and parent["tool_codes_sha256"] != sha(
            codes_path
        ):
            raise ValueError("Existing ToolWeaver tokens belong to a different code map")
        new_tokens = [token for token in tokens if token not in vocabulary]
        tokenizer.add_tokens(
            [AddedToken(token, normalized=False, special=False) for token in new_tokens]
        )
        if parent:
            parent_hash = sha(parent_path)
    else:
        if (
            parent.get("stage") != "toolweaver_alignment"
            or parent.get("status") != "completed"
            or parent.get("tool_codes_sha256") != sha(codes_path)
        ):
            raise ValueError(
                "Bundle SFT must start from completed retrieval alignment using this code map"
            )
        verify_checkpoint_manifest(args.base_model)
        original_vocab = parent["original_vocab_size"]
        parent_hash = sha(parent_path)
    code_ids = {}
    for token in tokens:
        ids = tokenizer(token, add_special_tokens=False)["input_ids"]
        if len(ids) != 1 or ids[0] < original_vocab:
            raise ValueError("Every code must occupy one distinct added vocabulary row")
        code_ids[token] = ids[0]
    tokenizer.pad_token = tokenizer.eos_token
    examples, counts = prepare_examples(
        data_path, tokenizer, code_ids, codes["code_length"], args.max_length
    )
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Preserve existing checkpoints; output directory must be fresh")
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.0,
        bf16=args.bf16,
        optim="adamw_torch",
        seed=args.seed,
        data_seed=args.seed,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        deepspeed=str(args.deepspeed) if args.deepspeed else None,
        save_strategy="epoch",
        save_only_model=True,
        save_total_limit=args.save_total_limit,
        logging_steps=1,
        report_to=[],
        remove_unused_columns=False,
        ddp_find_unused_parameters=False if args.lora else None,
    )
    actual_batch = args.batch_size * args.grad_accum * training_args.world_size
    if args.global_batch_size and actual_batch != args.global_batch_size:
        raise ValueError(f"Actual effective batch {actual_batch} != declared {args.global_batch_size}")
    load_kwargs = {
        "local_files_only": not args.allow_download,
        "torch_dtype": torch.bfloat16 if args.bf16 else torch.float32,
    }
    if args.attn_implementation:
        load_kwargs["attn_implementation"] = args.attn_implementation
    model = load_causal_checkpoint(args.base_model, tokenizer, is_trainable=args.lora, **load_kwargs)
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError("Declared training context exceeds the backbone context window")
    if args.stage == "alignment":
        if model.get_input_embeddings().weight.shape[0] != len(tokenizer):
            model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        initialization = initialize_code_rows(
            model, catalog, codes, vocabulary, code_ids, new_tokens, memorized=memorized
        )
    else:
        initialization = parent.get("code_initialization", {})
    if model.get_input_embeddings().weight.shape[0] != len(tokenizer):
        raise ValueError("Checkpoint/tokenizer vocabulary mismatch")
    model.config.use_cache = False
    if args.lora:
        from peft import LoraConfig, PeftModel, get_peft_model

        if not isinstance(model, PeftModel):
            model = get_peft_model(
                model,
                LoraConfig(
                    r=args.lora_r,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=args.lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=[
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                    trainable_token_indices={
                        "embed_tokens": list(code_ids.values()),
                        "lm_head": list(code_ids.values()),
                    },
                ),
            )
        elif not getattr(model.peft_config["default"], "trainable_token_indices", None):
            raise ValueError("Parent adapter does not include trainable ToolWeaver input/output rows")
    else:
        model.requires_grad_(True)
    provenance = {
        "version": VERSION,
        "stage": "toolweaver_" + args.stage,
        "status": "running",
        "upstream_commit": UPSTREAM_COMMIT,
        "base_model": str(args.base_model.resolve()),
        "catalog_sha256": sha(catalog_path),
        "tool_codes_sha256": sha(codes_path),
        "training_data_sha256": sha(data_path),
        "lm_data_provenance_sha256": sha(args.data_dir / "lm_data_provenance.json"),
        "trainer_sha256": sha(Path(__file__)),
        "original_vocab_size": original_vocab,
        "added_code_tokens": len(new_tokens),
        "total_code_tokens": len(tokens),
        "code_length": codes["code_length"],
        "checkpoint_vocab_size_before_extension": checkpoint_vocab,
        "parent_training_provenance_sha256": parent_hash,
        "prompt_policy": PROMPT_POLICY,
        "prompt_behavior": "complete query; same explicit single BOS during training and inference",
        "supervision": "causal cross entropy on all assistant hierarchical code tokens and final EOT",
        "new_token_initialization": initialization.get("method"),
        "code_initialization": initialization,
        "parameter_training": "LoRA plus selected TW input/output rows; all old memory rows frozen"
        if args.lora
        else "full model",
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout}
        if args.lora
        else None,
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "checkpoint_format": "PEFT adapter with TW input/output row weights and preserved ToolGen memory base"
        if args.lora
        else "full HF",
        "adaptation": "query-only whole-bundle recommendation replaces original trajectory alignment",
        "validation_or_test_targets_used": False,
        "data_validation": counts,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "training_arguments": training_args.to_dict(),
        "effective_batch_size": actual_batch,
    }

    class SaveProvenance(TrainerCallback):
        def on_save(self, training_args, state, control, **kwargs):
            if not state.is_world_process_zero:
                return
            checkpoint = Path(training_args.output_dir) / f"checkpoint-{state.global_step}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            current = dict(
                provenance,
                status="completed",
                checkpoint_epoch=state.epoch,
                checkpoint_global_step=state.global_step,
            )
            write_json(checkpoint / "training_provenance.json", current)
            write_json(checkpoint / "tool_codes.json", codes)
            model.config.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            write_checkpoint_manifest(checkpoint)

    def collate(instances):
        return {
            key: pad_sequence(
                [torch.tensor(row[key], dtype=torch.long) for row in instances],
                batch_first=True,
                padding_value=-100
                if key == "labels"
                else (0 if key == "attention_mask" else tokenizer.pad_token_id),
            )
            for key in ("input_ids", "attention_mask", "labels")
        }

    class ToolWeaverTrainer(Trainer):
        def _save(self, output_dir=None, state_dict=None):
            if not args.lora:
                return super()._save(output_dir, state_dict)
            destination = Path(output_dir or self.args.output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            # TW row parameters are already part of the adapter state. Avoid
            # PEFT's automatic full-embedding save after vocabulary extension.
            self.model.save_pretrained(
                destination, state_dict=state_dict, save_embedding_layers=False, safe_serialization=True
            )
            self.model.config.save_pretrained(destination)
            tokenizer.save_pretrained(destination)
            torch.save(self.args, destination / "training_args.bin")

    trainer = ToolWeaverTrainer(
        model=model,
        args=training_args,
        train_dataset=examples,
        data_collator=collate,
        callbacks=[SaveProvenance()],
    )
    if trainer.is_world_process_zero():
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir / "training_provenance.json", provenance)
        write_json(args.output_dir / "tool_codes.json", codes)
        model.config.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(
            json.dumps(
                {
                    "code_initialization": initialization,
                    "trainable_parameters": provenance["trainable_parameters"],
                    "parameter_training": provenance["parameter_training"],
                }
            ),
            flush=True,
        )
    trainer.train()
    trainer.save_model(str(args.output_dir))
    trainer.save_state()
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir)
        write_json(
            args.output_dir / "training_provenance.json",
            dict(
                provenance,
                status="completed",
                checkpoint_epoch=trainer.state.epoch,
                checkpoint_global_step=trainer.state.global_step,
            ),
        )
        write_checkpoint_manifest(args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("alignment", "bundle"), required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--grad-accum", type=int, required=True)
    parser.add_argument(
        "--global-batch-size",
        type=int,
        default=1024,
        help="0 disables the declared effective-batch assertion",
    )
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-length", type=int, default=6144)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deepspeed", type=Path)
    parser.add_argument("--save-total-limit", type=int)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 5 if args.stage == "alignment" else 2
    if min(args.batch_size, args.grad_accum, args.epochs, args.max_length) <= 0:
        parser.error("Training sizes and epoch count must be positive")
    run(args)
