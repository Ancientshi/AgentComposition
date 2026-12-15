"""Adapt the generator on the reversed or nested SkillsBench training split."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def prepare(args):
    from transformers import AutoTokenizer

    # Use the original generator's completion-only masking and sequence guard.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training/generator"))
    from compact_context import encode_supervision

    dataset = args.source / "dataset/SkillBench"
    split_path = args.source / "dataset/SkillBench_SFT_v1/split_manifest.json"
    prompts_path = args.source / "EXP/SkillBench_FROZEN_97/prepared.json"
    catalog_path = args.source / "EXP/SkillsBench_TEST19_20260923/catalog_map.json"
    questions_path = dataset / "canonical/questions/merge.json"
    agents_path = dataset / "agents/merge.json"
    rankings_path = dataset / "canonical/rankings/merge.json"
    split = read(split_path)["query_ids"]
    original_train_ids = sorted(split["val"] + split["test"])
    original_test_ids = sorted(split["train"])
    assert len(original_train_ids) == len(set(original_train_ids)) == 19
    assert len(original_test_ids) == len(set(original_test_ids)) == 78
    train_ids, test_ids = original_train_ids, original_test_ids
    nested = None
    if args.split:
        nested_path = args.split / "protocol.json"
        nested = read(nested_path)
        train_ids, test_ids = nested["train_ids"], nested["test_ids"]
        assert set(original_train_ids) <= set(train_ids)
        assert set(test_ids) <= set(original_test_ids)
    questions = read(questions_path)
    assert len(train_ids) == len(set(train_ids)) and len(test_ids) == len(set(test_ids))
    assert not set(train_ids) & set(test_ids)
    assert set(train_ids + test_ids) == set(questions)
    train_tasks = {questions[sid]["metadata"]["task_id"] for sid in train_ids}
    test_tasks = {questions[sid]["metadata"]["task_id"] for sid in test_ids}
    assert (len(train_tasks), len(test_tasks)) == ((40, 39) if nested else (16, 63))
    assert not train_tasks & test_tasks
    if nested:
        assert train_tasks == set(nested["train_tasks"]) and test_tasks == set(nested["test_tasks"])
        assert Path(nested["initial_checkpoint"]).resolve() == args.init.resolve()
    normalize = lambda text: " ".join(text.casefold().split())
    train_queries = {normalize(questions[sid]["input"]) for sid in train_ids}
    test_queries = {normalize(questions[sid]["input"]) for sid in test_ids}
    assert len(train_queries) == len(train_ids) and len(test_queries) == len(test_ids)
    assert not train_queries & test_queries

    agents = read(agents_path)
    rankings = read(rankings_path)["rankings"]
    prompts = {row["sample_id"]: row for row in read(prompts_path)}
    catalog = read(catalog_path)
    tool_tokens = {identifier: token for token, identifier in catalog["components"].items()}
    model_tokens = {identifier: token for token, identifier in catalog["llms"].items()}
    assert len(tool_tokens) == 175 and len(model_tokens) == 19
    tokenizer = AutoTokenizer.from_pretrained(args.init, local_files_only=True)
    rows, unresolved = [], 0
    for sid in train_ids:
        question = questions[sid]
        prompt = prompts[sid]
        assert prompt["query"] == question["input"]
        seen_targets = set()
        for aid in rankings[sid]:
            agent = agents[aid]
            name = (agent.get("M") or {}).get("name")
            if not name:
                unresolved += 1
                continue
            tools = sorted(tool_tokens[tool] for tool in agent["T"]["tools"])
            assert 1 <= len(tools) <= 10
            target = " ".join([model_tokens[name], "<TOOL_SEP>", *tools, "<SPECIAL_END>"])
            if target in seen_targets:
                continue
            seen_targets.add(target)
            encoded = encode_supervision(prompt["prompt"], target, tokenizer, 8192)
            rows.append(
                {
                    "sample_id": sid,
                    "task_id": question["metadata"]["task_id"],
                    "agent_id": aid,
                    "target": target,
                    **encoded,
                }
            )
    if not nested:
        assert len(rows) == 109 and unresolved == 1
    else:
        assert len(rows) == nested["train_resolved_pairs"]
        assert unresolved == nested["train_tool_only_pairs"]
    assert {row["sample_id"] for row in rows} == set(train_ids)
    lineage = {}
    if nested:
        prior_data = read(args.continue_from / "fit_data.json")
        prior_train = args.continue_from / "train.jsonl"
        assert prior_data["train_ids"] == original_train_ids
        assert prior_data["test_ids"] == original_test_ids
        assert (
            Path(prior_data["initial_checkpoint"]).resolve()
            == (args.adapter or args.source / "model_save/generative_v10_compact").resolve()
        )
        assert prior_data["train_sha256"] == sha(prior_train)
        previous_rows = [json.loads(line) for line in prior_train.read_text().splitlines()]
        retained_rows = [row for row in rows if row["sample_id"] in set(original_train_ids)]
        by_identity = lambda row: (row["sample_id"], row["agent_id"], row["target"])
        assert len(previous_rows) == len(retained_rows) == 109
        assert sorted(previous_rows, key=by_identity) == sorted(retained_rows, key=by_identity)
        lineage = {
            "nested_split_sha256": sha(nested_path),
            "previous_fit_data_sha256": sha(args.continue_from / "fit_data.json"),
            "retained_previous_training_queries": len(original_train_ids),
            "retained_previous_training_pairs": len(retained_rows),
        }
    args.out.mkdir(parents=True, exist_ok=True)
    train_path = args.out / "train.jsonl"
    if train_path.exists() or (args.out / "fit_data.json").exists():
        raise FileExistsError("Choose a fresh adaptation data directory")
    train_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    write_json(
        args.out / "fit_data.json",
        {
            "train_ids": train_ids,
            "test_ids": test_ids,
            "train_tasks": sorted(train_tasks),
            "test_tasks": sorted(test_tasks),
            "train_pairs": len(rows),
            "unresolved_train_pairs": unresolved,
            "train_sha256": sha(train_path),
            "initial_checkpoint": str(args.init.resolve()),
            "maximum_train_sequence_tokens": max(len(row["input_ids"]) for row in rows),
            "sources": {
                str(path): sha(path)
                for path in [
                    split_path,
                    prompts_path,
                    catalog_path,
                    questions_path,
                    agents_path,
                    rankings_path,
                ]
            },
            **lineage,
        },
    )
    print(
        f"Prepared {len(rows)} pairs from {len(train_ids)} queries in {len(train_tasks)} tasks.",
        flush=True,
    )


def train(args):
    import torch
    from accelerate import PartialState
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    state = PartialState()
    set_seed(42)
    data = read(args.out / "fit_data.json")
    train_path = args.out / "train.jsonl"
    assert sha(train_path) == data["train_sha256"]
    assert str(args.init.resolve()) == data["initial_checkpoint"]
    assert not set(data["train_ids"]) & set(data["test_ids"])
    assert not set(data["train_tasks"]) & set(data["test_tasks"])
    if args.split:
        nested_path = args.split / "protocol.json"
        nested = read(nested_path)
        assert data["nested_split_sha256"] == sha(nested_path)
        assert data["train_ids"] == nested["train_ids"] and data["test_ids"] == nested["test_ids"]
        assert data["retained_previous_training_pairs"] == 109
        assert data["previous_fit_data_sha256"] == sha(args.continue_from / "fit_data.json")
    else:
        assert (
            args.init.resolve()
            == (args.adapter or args.source / "model_save/generative_v10_compact").resolve()
        )
        assert data["train_pairs"] == 109 and len(data["train_ids"]) == 19
        assert len(data["test_ids"]) == 78
    assert 8 % state.num_processes == 0
    accumulation = 8 // state.num_processes
    checkpoint = args.out / "checkpoint-final"
    if state.is_main_process:
        if checkpoint.exists() or (args.out / "COMPLETE.json").exists():
            raise FileExistsError("Choose a fresh checkpoint directory")
        initial_sha = sha(args.init / "adapter_model.safetensors")
        lineage = {}
        if args.continue_from:
            predecessor_path = args.continue_from / "COMPLETE.json"
            predecessor = read(predecessor_path)
            assert predecessor["status"] == "complete" and predecessor["epoch"] == 3
            assert Path(predecessor["checkpoint"]).resolve() == args.init.resolve()
            assert predecessor["adapter_sha256"] == nested["initial_adapter_sha256"] == initial_sha
            assert (args.continue_from / "fit_exit").read_text().strip() == "0"
            lineage = {
                "predecessor_complete_sha256": sha(predecessor_path),
                "nested_split_sha256": data["nested_split_sha256"],
                "optimizer": "fresh optimizer for checkpoint continuation",
            }
        write_json(
            args.out / "fit_protocol.json",
            {
                "source": str(args.source),
                "base_model": str(args.base_model),
                "initial_checkpoint": str(args.init.resolve()),
                "initial_adapter_sha256": initial_sha,
                "epochs": 3,
                "effective_batch_size": 8,
                "world_size": state.num_processes,
                "microbatch": 1,
                "gradient_accumulation_steps": accumulation,
                "learning_rate": 5e-5,
                "schedule": "cosine",
                "warmup_ratio": 0.1,
                "seed": 42,
                "precision": "bfloat16",
                "trainable": "LoRA only",
                "critic": False,
                "checkpoint_selection": "fixed final epoch 3",
                "fit_data_sha256": sha(args.out / "fit_data.json"),
                "fit_code_sha256": sha(Path(__file__)),
                **lineage,
            },
        )
    state.wait_for_everyone()
    tokenizer = AutoTokenizer.from_pretrained(args.init, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model = PeftModel.from_pretrained(base, args.init, is_trainable=True)
    for name, param in model.named_parameters():
        param.requires_grad_("lora_" in name)
    model.config.use_cache = False
    if state.is_main_process:
        model.print_trainable_parameters()
    dataset = load_dataset("json", data_files=str(train_path), split="train")
    assert len(dataset) == data["train_pairs"] and set(dataset["sample_id"]) == set(data["train_ids"])
    dataset = dataset.select_columns(["input_ids", "attention_mask", "labels"])
    training = TrainingArguments(
        output_dir=str(args.out / "trainer"),
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=accumulation,
        learning_rate=5e-5,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=1,
        save_strategy="no",
        eval_strategy="no",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        report_to="none",
        seed=42,
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=None, padding=True, label_pad_token_id=-100
    )
    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=collator,
    )
    start = time.monotonic()
    result = trainer.train()
    assert abs(trainer.state.epoch - 3) < 1e-6
    trainer.save_model(str(checkpoint))
    state.wait_for_everyone()
    if state.is_main_process:
        tokenizer.save_pretrained(checkpoint)
        trainer.save_state()
        write_json(
            args.out / "COMPLETE.json",
            {
                "status": "complete",
                "checkpoint": str(checkpoint),
                "epoch": trainer.state.epoch,
                "global_step": trainer.state.global_step,
                "training_metrics": result.metrics,
                "adapter_sha256": sha(checkpoint / "adapter_model.safetensors"),
                "elapsed_sec": time.monotonic() - start,
            },
        )
        print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--base-model",
        type=Path,
        default=Path(os.environ.get("BASE_MODEL", "checkpoints/base/Meta-Llama-3-8B")),
    )
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--split", type=Path, help="Directory of the frozen nested split protocol")
    parser.add_argument(
        "--continue-from", type=Path, help="Completed original reverse-split fit directory"
    )
    args = parser.parse_args()
    if bool(args.split) != bool(args.continue_from):
        parser.error("The nested split and its predecessor fit are required together")
    args.init = (
        args.continue_from / "checkpoint-final"
        if args.continue_from
        else args.adapter or args.source / "model_save/generative_v10_compact"
    )
    (prepare if args.stage == "prepare" else train)(args)
