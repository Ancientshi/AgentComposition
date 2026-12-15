"""Continue original V10 LoRA on native BFCL or SWE positive configurations.

Training and development are separate, task-weighted, and test files are never
opened. Select the minimum development completion loss, including step zero.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import time


# Pinned current repository source (the reorganized copy imports agentcomposition.paths).
SCORER_SHA = "fad59e9e0e6fa42cf373b2dff1e9cf166507bf5ca0fad53afcc6335e88539413"
EXPECTED_TRAINABLE = 41943040


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    keys = [(row["source"], row["task_id"]) for row in rows]
    if not rows or len(keys) != len(set(keys)):
        raise ValueError("Expected nonempty, distinct task rows: " + str(path))
    return rows


def build_input(row, renderer, tokenizer, budget):
    """Use the archived V10 external-inventory renderer without inspecting labels."""
    models = [item["token"] for item in row["models"]]
    tools = [item["token"] for item in row["tools"]]
    descriptions = {item["token"]: item["description"] for item in row["models"] + row["tools"]}
    if not models or len(descriptions) != len(models) + len(tools):
        raise ValueError("Model/tool identifiers must be distinct")
    parsed = models, tools, [], descriptions, {}, {}
    for tool_budget, model_budget in ((32, 48), (24, 40), (16, 32), (8, 16), (0, 0)):
        context = renderer.render(parsed, tokenizer, tool_budget, model_budget)
        prompt = renderer.prompt_text(context, row["query"])
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        if len(ids) <= budget:
            return context, prompt, ids, models, tools
    raise ValueError("Inventory and query exceed prompt budget: " + row["task_id"])


def encode_tasks(rows, renderer, scorer, tokenizer, prompt_budget, sequence_budget):
    tasks = []
    for row in rows:
        context, prompt, prompt_ids, models, tools = build_input(row, renderer, tokenizer, prompt_budget)
        extracted_models, extracted_tools = scorer.extract_candidates_from_context(context)
        if extracted_models != models or set(extracted_tools) != set(tools):
            raise ValueError("Candidate parser changed inventory: " + row["task_id"])
        task, seen = [], set()
        for positive in row["positives"]:
            model, selected = positive["llm"], positive["tools"]
            key = model, tuple(sorted(selected))
            if (
                model not in models
                or len(selected) != len(set(selected))
                or not set(selected) <= set(tools)
                or key in seen
            ):
                raise ValueError("Invalid/repeated positive: " + row["task_id"])
            seen.add(key)
            target = scorer.build_strict_text(
                llm_token=model,
                tool_tokens=selected,
                tool_sep_token="<TOOL_SEP>",
                end_token="<SPECIAL_END>",
                tool_empty_token="<TOOL_EMPTY>",
            )
            encoded = renderer.encode_supervision(prompt, target, tokenizer, sequence_budget)
            if encoded["input_ids"][: len(prompt_ids)] != prompt_ids:
                raise ValueError("Train/inference prompt-token boundary mismatch")
            task.append((encoded["input_ids"], len(prompt_ids)))
        if not task:
            raise ValueError("No positive configurations: " + row["task_id"])
        tasks.append(task)
    return tasks


def completion_losses(model, examples, pad_id, logits_arg, device):
    """Mean CE per completion, with no prompt/padding and only trailing logits."""
    import torch
    from torch.nn import functional as F

    width = max(len(ids) for ids, _ in examples)
    # Include right-padding when determining the earliest supervised position.
    tail = min(width, max(width - start for _, start in examples) + 1)
    inputs, masks, targets = [], [], []
    for ids, start in examples:
        padding = width - len(ids)
        inputs.append(ids + [pad_id] * padding)
        masks.append([1] * len(ids) + [0] * padding)
        targets.append(([-100] * start + ids[start:] + [-100] * padding)[1 - tail :])
    labels = torch.tensor(targets, device=device)
    counts = labels.ne(-100).sum(dim=1)
    if not bool(torch.all(counts > 0)):
        raise ValueError("Every completion must retain supervised tokens")
    result = model(
        input_ids=torch.tensor(inputs, device=device),
        attention_mask=torch.tensor(masks, device=device),
        use_cache=False,
        **{logits_arg: tail},
    )
    logits = result.logits[:, -tail:-1, :]
    losses = F.cross_entropy(logits.float().transpose(1, 2), labels, reduction="none")
    return losses.sum(dim=1) / counts


def tensor_fingerprint(named_parameters):
    """Hash tensor bytes incrementally, avoiding a complete CPU copy of large heads."""
    import torch

    digest = hashlib.sha256()
    for name, parameter in named_parameters:
        digest.update(name.encode())
        digest.update(str(tuple(parameter.shape)).encode())
        flat = parameter.detach().reshape(-1)
        for start in range(0, flat.numel(), 4 * 1024 * 1024):
            digest.update(
                flat[start : start + 4 * 1024 * 1024].cpu().contiguous().view(torch.uint8).numpy()
            )
    return digest.hexdigest()


def sum_gradients(parameters):
    """Reduce once per dtype after all local forwards; unused gradients are zero."""
    import torch
    import torch.distributed as dist

    by_dtype = {}
    for parameter in parameters:
        by_dtype.setdefault(parameter.dtype, []).append(parameter)
    for group in by_dtype.values():
        flat = torch.cat(
            [
                parameter.grad.reshape(-1)
                if parameter.grad is not None
                else torch.zeros_like(parameter).reshape(-1)
                for parameter in group
            ]
        )
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        offset = 0
        for parameter in group:
            end = offset + parameter.numel()
            parameter.grad = flat[offset:end].view_as(parameter)
            offset = end


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "train", "dev", "adapter", "base-model", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--learning-rate", type=float, default=2e-5)
    cli.add_argument("--tasks-per-step", type=int, default=8)
    cli.add_argument("--microbatch", type=int, default=1)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--expected-adapter-sha256", help="Optional digest for the initial adapter")
    args = cli.parse_args()
    if (
        min(args.epochs, args.tasks_per_step, args.microbatch) < 1
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        cli.error("Schedule values must be positive and finite")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not 0 <= rank < world_size or local_rank < 0:
        cli.error("Invalid distributed worker identity")
    if rank == 0:
        if args.output.exists():
            raise FileExistsError("Refusing to overwrite training output: " + str(args.output))
        args.output.mkdir(parents=True)
    started = time.monotonic()

    def status(stage, **values):
        if rank != 0:
            return
        value = {"stage": stage, "elapsed_seconds": round(time.monotonic() - started, 2), **values}
        write(args.output / "STATUS.json", value)
        print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)

    try:
        import torch
        import torch.distributed as dist
        from peft import PeftModel
        from transformers import AutoConfig, AutoModelForCausalLM, set_seed

        if not torch.cuda.is_available():
            raise RuntimeError("This trainer requires CUDA")
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        if world_size > 1:
            dist.init_process_group(backend="nccl")
            dist.barrier()
        sys.path.insert(0, str(args.project))
        from experiments.transfer.beam import import_scorer
        from training.generator import compact_context

        initial_sha = sha(args.adapter / "adapter_model.safetensors")
        parent = json.loads((args.adapter / "training_provenance.json").read_text())
        scorer_path = args.project / "inference/run_infer_v13_batch_eval_sota.py"
        if (args.expected_adapter_sha256 and initial_sha != args.expected_adapter_sha256) or sha(
            scorer_path
        ) != SCORER_SHA:
            raise ValueError("Check the initial adapter and pinned search implementation")
        if sha(Path(compact_context.__file__)) != parent["context_sha256"]:
            raise ValueError("V10 compact renderer changed")
        train_rows, dev_rows = read_rows(args.train), read_rows(args.dev)
        train_keys = {(row["source"], row["task_id"]) for row in train_rows}
        dev_keys = {(row["source"], row["task_id"]) for row in dev_rows}
        sources = {row["source"] for row in train_rows + dev_rows}
        if len(sources) != 1 or not train_keys.isdisjoint(dev_keys):
            raise ValueError("Require one source and disjoint train/development tasks")
        normalize = lambda value: " ".join(value.casefold().split())
        if {normalize(row["query"]) for row in train_rows} & {
            normalize(row["query"]) for row in dev_rows
        }:
            raise ValueError("Train/development query overlap")
        set_seed(args.seed)
        rng = random.Random(args.seed)
        scorer = import_scorer(scorer_path)
        tokenizer = scorer.load_tokenizer_peft_aware(str(args.adapter), str(args.base_model))
        config = AutoConfig.from_pretrained(args.base_model, local_files_only=True)
        train, dev = (
            encode_tasks(
                rows,
                compact_context,
                scorer,
                tokenizer,
                parent["max_prompt_tokens"],
                config.max_position_embeddings,
            )
            for rows in (train_rows, dev_rows)
        )
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        status(
            "encoded",
            train_tasks=len(train),
            dev_tasks=len(dev),
            train_positives=sum(map(len, train)),
            dev_positives=sum(map(len, dev)),
        )
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": str(device)},
        )
        logits_arg = next(
            (
                name
                for name in ("logits_to_keep", "num_logits_to_keep")
                if name in inspect.signature(base.forward).parameters
            ),
            None,
        )
        if logits_arg is None:
            raise RuntimeError("Runtime must support trailing-logit output")
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        trainable, frozen_saved = [], []
        for name, parameter in model.named_parameters():
            learn = ".lora_A." in name or ".lora_B." in name
            parameter.requires_grad_(learn)
            if learn:
                trainable.append((name, parameter))
            elif ".modules_to_save." in name:
                frozen_saved.append((name, parameter))
        if sum(parameter.numel() for _, parameter in trainable) != EXPECTED_TRAINABLE:
            raise ValueError("Unexpected V10 LoRA parameter count")
        if not any("embed_tokens" in name for name, _ in frozen_saved) or not any(
            "lm_head" in name for name, _ in frozen_saved
        ):
            raise ValueError("Original embedding/head overrides were not loaded")
        vocab_size = model.get_input_embeddings().weight.shape[0]
        if max(max(ids) for tasks in (train, dev) for task in tasks for ids, _ in task) >= vocab_size:
            raise ValueError("Token IDs exceed frozen embedding vocabulary")
        initial_lora = tensor_fingerprint(trainable) if rank == 0 else None
        initial_saved = tensor_fingerprint(frozen_saved) if rank == 0 else None
        parameters = [parameter for _, parameter in trainable]
        optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.0)
        protocol = {
            "source": next(iter(sources)),
            "seed": args.seed,
            "critic": False,
            "initial_checkpoint": str(args.adapter),
            "initial_adapter_sha256": initial_sha,
            "base_model": str(args.base_model),
            "base_config_sha256": sha(args.base_model / "config.json"),
            "context_version": parent["context_version"],
            "context_sha256": parent["context_sha256"],
            "max_prompt_tokens": parent["max_prompt_tokens"],
            "train_input_sha256": sha(args.train),
            "dev_input_sha256": sha(args.dev),
            "train_tasks": len(train),
            "dev_tasks": len(dev),
            "train_positives": sum(map(len, train)),
            "dev_positives": sum(map(len, dev)),
            "train_ids": sorted(train_keys),
            "dev_ids": sorted(dev_keys),
            "test_loaded": False,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "tasks_per_step": args.tasks_per_step,
            "microbatch": args.microbatch,
            "optimizer": "AdamW",
            "weight_decay": 0.0,
            "gradient_clip_norm": 1.0,
            "lr_schedule": "constant",
            "world_size": world_size,
            "distributed_batch": "group[rank::world_size], fixed effective task batch across workers",
            "gradient_reduction": "Manual flat LoRA all_reduce SUM after local task-weighted losses; no DDP",
            "validation_parallelism": "Replicated development evaluation; rank-zero scalar broadcast for checkpoint selection",
            "initialization_seed_all_ranks": args.seed,
            "dropout_seed_by_rank": [args.seed + worker for worker in range(world_size)],
            "objective": "Mean token CE within positive; equal positive configurations within task; equal tasks",
            "selection": "Minimum task-macro development completion loss, including epoch zero; earliest tie",
            "trainable": "LoRA only",
            "trainable_parameters": EXPECTED_TRAINABLE,
            "frozen_saved_modules": [name for name, _ in frozen_saved],
            "initial_lora_sha256": initial_lora,
            "initial_frozen_saved_sha256": initial_saved,
            "vocabulary_extended": False,
            "tokenizer_length": len(tokenizer),
            "embedding_rows": vocab_size,
            "max_sequence_tokens": max(
                len(ids) for tasks in (train, dev) for task in tasks for ids, _ in task
            ),
            "precision": "base bfloat16; PEFT adapter default dtype",
            "attention": "sdpa",
            "logits_argument": logits_arg,
            "runtime_versions": {
                name: importlib.import_module(name).__version__
                for name in ("torch", "transformers", "peft", "numpy")
            },
            "trainer_sha256": sha(Path(__file__)),
            "scorer_sha256": sha(scorer_path),
        }
        if rank == 0:
            write(args.output / "protocol.json", protocol)

        def evaluate(epoch):
            model.eval()
            per_task = []
            with torch.inference_mode():
                for index, task in enumerate(dev):
                    total = 0.0
                    for offset in range(0, len(task), args.microbatch):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            values = completion_losses(
                                model,
                                task[offset : offset + args.microbatch],
                                pad_id,
                                logits_arg,
                                device,
                            )
                        total += float(values.sum())
                    value = total / len(task)
                    if not math.isfinite(value):
                        raise RuntimeError("Nonfinite development loss")
                    per_task.append({"task_id": dev_rows[index]["task_id"], "loss": value})
                    if (index + 1) % 10 == 0 or index + 1 == len(dev):
                        status("validation", epoch=epoch, tasks=index + 1, total_tasks=len(dev))
            loss = sum(row["loss"] for row in per_task) / len(per_task)
            if world_size > 1:
                value = torch.tensor(loss, device=device, dtype=torch.float64)
                dist.broadcast(value, src=0)
                loss = float(value)
            return loss, per_task

        def snapshot():
            if rank != 0:
                return None
            return {name: parameter.detach().cpu().clone() for name, parameter in trainable}

        loss, per_task = evaluate(0)
        history = [{"epoch": 0, "step": 0, "dev_loss": loss, "dev_per_task": per_task}]
        best_loss, best_epoch, best_step, best_weights = loss, 0, 0, snapshot()
        if rank == 0:
            write(args.output / "history.json", history)
        status("validated", epoch=0, dev_loss=loss, best_epoch=0)
        step = 0
        torch.manual_seed(args.seed + rank)
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = list(range(len(train)))
            rng.shuffle(order)
            epoch_loss = 0.0
            for start in range(0, len(order), args.tasks_per_step):
                group = order[start : start + args.tasks_per_step]
                optimizer.zero_grad(set_to_none=True)
                group_loss = 0.0
                for index in group[rank::world_size]:
                    task = train[index]
                    weight = 1.0 / (len(group) * len(task))
                    for offset in range(0, len(task), args.microbatch):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            value = (
                                completion_losses(
                                    model,
                                    task[offset : offset + args.microbatch],
                                    pad_id,
                                    logits_arg,
                                    device,
                                ).sum()
                                * weight
                            )
                        value.backward()
                        group_loss += float(value.detach())
                        del value
                if world_size > 1:
                    sum_gradients(parameters)
                    value = torch.tensor(group_loss, device=device, dtype=torch.float64)
                    dist.all_reduce(value, op=dist.ReduceOp.SUM)
                    group_loss = float(value)
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                if not math.isfinite(group_loss):
                    raise RuntimeError("Nonfinite training loss")
                optimizer.step()
                step += 1
                epoch_loss += len(group) * group_loss
                status(
                    "training",
                    epoch=epoch,
                    step=step,
                    tasks=start + len(group),
                    total_tasks=len(train),
                    loss=group_loss,
                    grad_norm=float(grad_norm),
                )
            loss, per_task = evaluate(epoch)
            history.append(
                {
                    "epoch": epoch,
                    "step": step,
                    "train_loss": epoch_loss / len(train),
                    "dev_loss": loss,
                    "dev_per_task": per_task,
                    "elapsed_seconds": round(time.monotonic() - started, 2),
                }
            )
            if loss < best_loss:
                best_loss, best_epoch, best_step, best_weights = loss, epoch, step, snapshot()
            if rank == 0:
                write(args.output / "history.json", history)
            status("validated", epoch=epoch, dev_loss=loss, best_epoch=best_epoch, best_loss=best_loss)
        if rank != 0:
            dist.barrier()
            dist.destroy_process_group()
            return
        final_update_sha = tensor_fingerprint(trainable)
        if final_update_sha == initial_lora:
            raise RuntimeError("Training did not change the V10 LoRA parameters")
        with torch.no_grad():
            for name, parameter in trainable:
                parameter.copy_(best_weights[name].to(device=parameter.device, dtype=parameter.dtype))
        selected_sha = tensor_fingerprint(trainable)
        final_saved = tensor_fingerprint(frozen_saved)
        if final_saved != initial_saved:
            raise RuntimeError("Frozen embedding/head overrides changed during training")
        status("saving", best_epoch=best_epoch, best_step=best_step, best_loss=best_loss)
        checkpoint = args.output / "best"
        model.save_pretrained(checkpoint, safe_serialization=True)
        tokenizer.save_pretrained(checkpoint)
        adapter_sha = sha(checkpoint / "adapter_model.safetensors")
        complete = {
            "status": "complete",
            "source": next(iter(sources)),
            "checkpoint": str(checkpoint),
            "base_model": str(args.base_model),
            "checkpoint_sha256": adapter_sha,
            "adapter_sha256": adapter_sha,
            "initial_adapter_sha256": initial_sha,
            "best_epoch": best_epoch,
            "best_step": best_step,
            "best_loss": best_loss,
            "epochs_completed": args.epochs,
            "optimizer_steps": step,
            "initial_lora_sha256": initial_lora,
            "last_update_lora_sha256": final_update_sha,
            "selected_lora_sha256": selected_sha,
            "selected_original_weights": best_epoch == 0,
            "frozen_saved_modules_unchanged": True,
            "frozen_saved_sha256": final_saved,
            "protocol_sha256": sha(args.output / "protocol.json"),
            "history_sha256": sha(args.output / "history.json"),
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "critic": False,
        }
        write(
            checkpoint / "training_provenance.json",
            {
                **protocol,
                **complete,
                "max_prompt_tokens": parent["max_prompt_tokens"],
                "context_version": parent["context_version"],
                "context_sha256": parent["context_sha256"],
            },
        )
        write(args.output / "COMPLETE.json", complete)
        status("complete", **complete)
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()
    except Exception as error:
        status("failed", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    main()
