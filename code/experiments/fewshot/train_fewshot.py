"""Matched four-query adaptation; select by remaining15 validation, never test78."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import time

from stopping import stop_reason

LORA_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def query_ids(protocol, split):
    values = protocol.get(split + "_ids", protocol.get(split + "_query_ids"))
    if values is None:
        values = protocol.get("query_ids", {}).get(split)
    assert isinstance(values, list) and len(values) == len(set(values)), (
        "Missing/duplicate " + split + " IDs"
    )
    return set(values)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--job-root", type=Path, required=True)
    cli.add_argument("--method", choices=("Llama", "Ours"), required=True)
    cli.add_argument("--expected-adapter-sha256", help="Optional digest for the initial adapter")
    cli.add_argument("--adapter", type=Path)
    args = cli.parse_args()
    source, job_root = args.source.resolve(), args.job_root.resolve()
    data = job_root / "data"
    data_protocol_path = data / "protocol.json"
    data_protocol = read(data_protocol_path)
    train_path, val_path = data / "train.jsonl", data / "val.jsonl"
    train, val = (
        [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        for p in (train_path, val_path)
    )
    train_ids, val_ids, test_ids = (
        query_ids(data_protocol, split) for split in ("train", "val", "test")
    )
    assert len(train_ids) == 4 and len(val_ids) == 15 and len(test_ids) == 78
    assert train_ids.isdisjoint(val_ids) and (train_ids | val_ids).isdisjoint(test_ids)
    assert {r["sample_id"] for r in train} == train_ids and {r["sample_id"] for r in val} == val_ids
    train_tasks, val_tasks = ({r["task_id"] for r in rows} for rows in (train, val))
    assert train_tasks.isdisjoint(val_tasks), "Adaptation/validation task overlap"
    declared_test_tasks = data_protocol.get("test_task_ids", data_protocol.get("test_tasks"))
    if isinstance(declared_test_tasks, list):
        assert (train_tasks | val_tasks).isdisjoint(declared_test_tasks), "Target/test task overlap"
    data_hashes = {p.name: sha(p) for p in (train_path, val_path)}
    declared_hashes = data_protocol.get("data_sha256", data_protocol.get("data_hashes"))
    assert isinstance(declared_hashes, dict), "Protocol must bind tokenized training/validation files"
    assert all(declared_hashes[name] == value for name, value in data_hashes.items())
    seed = data_protocol.get("seed", 42)
    assert seed == 42
    out = job_root / "training" / args.method

    import torch
    import torch.distributed as dist
    import transformers
    import peft
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from peft import LoraConfig, PeftModel, get_peft_model

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    assert world in (1, 3), "This runner supports serial or three ranks per model"
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group(backend="nccl")
        assert dist.get_world_size() == world and dist.get_rank() == rank
    if rank == 0:
        assert not out.exists(), "Refusing to overwrite existing training run: " + str(out)
        out.mkdir(parents=True)
    if world > 1:
        dist.barrier()

    runtime_versions = {
        name: importlib.import_module(name).__version__
        for name in ("torch", "transformers", "peft", "numpy")
    }
    runtime_paths = {
        name: str(Path(importlib.import_module(name).__file__).resolve())
        for name in (
            "torch",
            "transformers",
            "peft",
            "numpy",
            "peft.tuners.lora",
            "peft.utils.other",
            "transformers.models.llama.modeling_llama",
        )
    }
    if rank == 0:
        print(
            json.dumps(
                {
                    "method": args.method,
                    "world_size": world,
                    "runtime_versions": runtime_versions,
                    "runtime_module_paths": runtime_paths,
                }
            ),
            flush=True,
        )
    base_path = Path(os.environ.get("BASE_MODEL", "checkpoints/base/Meta-Llama-3-8B"))
    initial = args.adapter or source / "model_save/generative_v10_compact"
    adapter_config = read(initial / "adapter_config.json")
    assert adapter_config["r"] == 16 and adapter_config["lora_alpha"] == 32
    assert (
        adapter_config["lora_dropout"] == 0.05 and set(adapter_config["target_modules"]) == LORA_MODULES
    )
    assert set(adapter_config["modules_to_save"]) == {"embed_tokens", "lm_head"}
    provenance = {
        "base_config_sha256": sha(base_path / "config.json"),
        "source_adapter_config_sha256": sha(initial / "adapter_config.json"),
        "source_adapter_expected_sha256": args.expected_adapter_sha256,
        "loads_v10_weights": args.method == "Ours",
    }
    if args.method == "Ours":
        source_hash = [sha(initial / "adapter_model.safetensors") if rank == 0 else None]
        if world > 1:
            dist.broadcast_object_list(source_hash, src=0)
        provenance["initial_adapter_sha256"] = source_hash[0]
        if (
            args.expected_adapter_sha256
            and provenance["initial_adapter_sha256"] != args.expected_adapter_sha256
        ):
            raise ValueError("Initial adapter digest mismatch")
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(
        initial if args.method == "Ours" else base_path, local_files_only=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    encoder_path = Path(__file__).resolve().parents[2] / "training/generator/compact_context.py"
    spec = importlib.util.spec_from_file_location("fewshot_compact_context", encoder_path)
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    if args.method == "Llama" and rank == 0:
        # Data are tokenized with V10; reject any mismatch to pristine Llama tokenization.
        for row in train + val:
            encoded = encoder.encode_supervision(row["prompt"], row["target"], tokenizer, 8192)
            assert all(encoded[key] == row[key] for key in ("input_ids", "attention_mask", "labels")), (
                "Base tokenizer differs from frozen data"
            )
    if world > 1:
        dist.barrier()
    base = AutoModelForCausalLM.from_pretrained(
        str(base_path), local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    if args.method == "Ours":
        model = PeftModel.from_pretrained(base, initial, is_trainable=True)
    else:
        model = get_peft_model(
            base,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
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
                modules_to_save=["embed_tokens", "lm_head"],
            ),
        )
        lora_b = [p for name, p in model.named_parameters() if "lora_B" in name]
        assert lora_b and all(torch.count_nonzero(p).item() == 0 for p in lora_b)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("lora_" in name)
    params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in params)
    assert trainable_count == 41943040, ("Unexpected LoRA parameter count", trainable_count)
    saved_modules = [name for name, p in model.named_parameters() if "modules_to_save" in name]
    assert any("embed_tokens" in name for name in saved_modules) and any(
        "lm_head" in name for name in saved_modules
    )
    assert all(not p.requires_grad for name, p in model.named_parameters() if "modules_to_save" in name)
    model = model.cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0)
    assert len({p.dtype for p in params}) == 1, "Flat gradient bucket requires one LoRA dtype"
    # Model initialization is seed42 on every rank. Independent dropout streams
    # are used only after identical initialization; data order keeps its own RNG.
    if world > 1:
        dropout_seed = seed + rank
        torch.manual_seed(dropout_seed)
        torch.cuda.manual_seed(dropout_seed)
    protocol = {
        "method": args.method,
        "seed": seed,
        "initial_checkpoint": str(initial if args.method == "Ours" else base_path),
        "base_model": str(base_path),
        **provenance,
        "data_protocol_sha256": sha(data_protocol_path),
        "data_sha256": data_hashes,
        "train_queries": 4,
        "validation_queries": 15,
        "test_queries": 78,
        "train_tasks": len(train_tasks),
        "validation_tasks": len(val_tasks),
        "train_pairs": len(train),
        "validation_pairs": len(val),
        "lr": 1e-5,
        "lr_schedule": "constant",
        "optimizer": "AdamW",
        "weight_decay": 0.0,
        "microbatch": 1,
        "gradient_accumulation": 4 if world == 1 else [2, 1, 1],
        "effective_batch": 4,
        "world_size": world,
        "global_batch": 4,
        "local_rows_per_update": [len(range(r, 4, world)) for r in range(world)],
        "gradient_reduction": "one flat LoRA gradient bucket, all_reduce SUM after each local loss divided by4; no DDP",
        "validation_parallelism": "rows sharded by rank; all_gather_object then original row order and task-macro aggregation",
        "initialization_seed_all_ranks": seed,
        "dropout_seed_by_rank": [seed + r for r in range(world)]
        if world > 1
        else "original serial RNG stream",
        "parallel_numerics": "Global objective and batch preserved; independent dropout streams and reduction order may differ from serial",
        "gradient_clip_norm": 1.0,
        "max_updates": 40,
        "eval_every": 2,
        "critic": False,
        "selection": "minimum task-macro validation completion loss including step zero",
        "validation_aggregation": "tokens within completion; positives within query; queries within task; equal tasks",
        "trainable_parameters": trainable_count,
        "trainable": "LoRA only",
        "frozen_modules_to_save": saved_modules,
        "tokenizer_verified_against_train_val": args.method == "Llama",
        "precision": "base bfloat16; PEFT default adapter dtype",
        "attention": "sdpa",
        "gradient_checkpointing": {"use_reentrant": False},
        "artificial_gpu_memory_cap": False,
        "runtime_versions": runtime_versions,
        "runtime_module_paths": runtime_paths,
        "code_sha256": sha(Path(__file__)),
        "stopping_sha256": sha(Path(__file__).with_name("stopping.py")),
        "encoding_code_sha256": sha(encoder_path),
    }
    if rank == 0:
        write(out / "protocol.json", protocol)

    def batch(row):
        return {
            key: torch.tensor([row[key]], device="cuda")
            for key in ("input_ids", "attention_mask", "labels")
        }

    def evaluate():
        model.eval()
        byquery, tasks = defaultdict(list), {}
        local = []
        with torch.inference_mode():
            for index in range(rank, len(val), world):
                row = val[index]
                loss = float(model(**batch(row)).loss)
                local.append((index, row["sample_id"], row["task_id"], loss))
        if world > 1:
            gathered = [None] * world
            dist.all_gather_object(gathered, local)
            records = sorted((item for part in gathered for item in part), key=lambda item: item[0])
        else:
            records = local
        assert [item[0] for item in records] == list(range(len(val)))
        for _, sid, task, loss in records:
            byquery[sid].append(loss)
            tasks[sid] = task
        bytask = defaultdict(list)
        for sid, values in byquery.items():
            bytask[tasks[sid]].append(sum(values) / len(values))
        per_task = {key: sum(values) / len(values) for key, values in bytask.items()}
        return sum(per_task.values()) / len(per_task), per_task

    def snapshot():
        if rank != 0:
            return None
        return {
            name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad
        }

    def sum_gradients():
        if world == 1:
            return
        with torch.no_grad():
            bucket = torch.cat(
                [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params]
            )
            dist.all_reduce(bucket, op=dist.ReduceOp.SUM)
            offset = 0
            for parameter in params:
                count = parameter.numel()
                value = bucket[offset : offset + count].view_as(parameter)
                if parameter.grad is None:
                    parameter.grad = value.clone()
                else:
                    parameter.grad.copy_(value)
                offset += count

    started = time.time()
    loss, per_task = evaluate()
    history = [{"step": 0, "loss": loss, "per_task": per_task}]
    best, beststep, weights, reason = loss, 0, snapshot(), "maximum_updates"
    if rank == 0:
        write(out / "history.json", history)
        print(args.method, "STEP", 0, "VAL", loss, flush=True)
    rng, order, cursor = random.Random(seed), [], 0
    for step in range(1, 41):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        training_loss = 0.0
        indices = []
        for _ in range(4):
            if cursor == len(order):
                order = list(range(len(train)))
                rng.shuffle(order)
                cursor = 0
            indices.append(order[cursor])
            cursor += 1
        for position in range(rank, 4, world):
            row = train[indices[position]]
            result = model(**batch(row))
            training_loss += float(result.loss.detach()) / 4
            (result.loss / 4).backward()
            del result
        sum_gradients()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if step % 2:
            continue
        if world > 1:
            total_loss = torch.tensor(training_loss, dtype=torch.float64, device="cuda")
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
            training_loss = float(total_loss)
        loss, per_task = evaluate()
        history.append(
            {
                "step": step,
                "loss": loss,
                "train_loss_last_batch": training_loss,
                "per_task": per_task,
                "elapsed_sec": time.time() - started,
            }
        )
        if loss < best:
            best, beststep, weights = loss, step, snapshot()
        if rank == 0:
            write(out / "history.json", history)
            print(args.method, "STEP", step, "VAL", loss, "BEST", beststep, flush=True)
        why = stop_reason(history)
        if why:
            reason = why
            break
    if reason == "nonfinite":
        raise RuntimeError("Nonfinite validation loss")
    if world > 1:
        dist.barrier()
    if rank == 0:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in weights:
                    p.copy_(weights[name].to(device=p.device, dtype=p.dtype))
        model.save_pretrained(out / "best")
        tokenizer.save_pretrained(out / "best")
        complete = {
            "status": "complete",
            "method": args.method,
            "best_step": beststep,
            "best_loss": best,
            "stopped_step": step,
            "stop_reason": reason,
            "elapsed_sec": time.time() - started,
            "checkpoint": str(out / "best"),
            "checkpoint_sha256": sha(out / "best/adapter_model.safetensors"),
            "base_model": str(base_path),
            "protocol_sha256": sha(out / "protocol.json"),
            "history_sha256": sha(out / "history.json"),
            "runtime_versions": runtime_versions,
            "runtime_module_paths": runtime_paths,
            "world_size": world,
            "effective_batch": 4,
        }
        write(out / "COMPLETE.json", complete)
        print("COMPLETE", json.dumps(complete), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
