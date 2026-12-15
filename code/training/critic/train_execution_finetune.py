"""Continue training the original Combined critic on verified executions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import math
import random

import torch
from torch.nn import functional as F
from transformers import get_linear_schedule_with_warmup

from train_execution_head import (
    ROOT,
    SERIALIZATION,
    balanced_weights,
    evaluate,
    file_sha256,
    jsonl,
    load_cases,
    load_combined,
    pairs_for,
    tokenize_case,
)


VERSION = "qt-v4-native-execution-finetune-v1"


def select_training_tasks(cases, train_ids, percent, seed):
    groups = defaultdict(list)
    for index in train_ids:
        case = cases[index]
        groups[case.row["source"], case.task].append(index)
    available = len(groups)
    if percent == 100:
        return groups, available
    ordered = sorted(groups, key=lambda key: sha256(repr((seed, key)).encode()).hexdigest())
    count = max(1, available * percent // 100)
    return {key: groups[key] for key in ordered[:count]}, available


def pack_tasks(task_groups, capacity, rng):
    groups = list(task_groups)
    rng.shuffle(groups)
    batch = []
    for group in groups:
        if len(group) > capacity:
            raise ValueError(
                f"Task has {len(group)} configurations, exceeding batch capacity {capacity}"
            )
        if len(batch) + len(group) > capacity:
            yield batch
            batch = []
        batch.extend(group)
    if batch:
        yield batch


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def historical_inputs(path, cases, tokenizer, max_length):
    expected = {(row["source"], row["trial_id"]): row for row in jsonl(path)}
    inputs = {}
    for i, case in enumerate(cases):
        key = case.row["source"], case.row["trial_id"]
        if key not in expected:
            continue
        row = expected[key]
        if (
            case.split != "test"
            or row["task_id"] != case.row["task_id"]
            or case.rewards != [row["reward"]]
        ):
            raise ValueError(f"Historical evaluation binding changed for {key}")
        ids = tokenizer.encode(row["text"], add_special_tokens=True)
        if len(ids) > max_length:
            raise ValueError(f"Historical critic input too long for {key}")
        case.row["candidate_id"] = row["candidate_id"]
        inputs[i] = ids
    if len(inputs) != len(expected):
        raise ValueError("Incomplete historical exact-input evaluation set")
    return inputs


def run(args):
    base_path = args.checkpoint_dir / "best_critic.pt"
    if file_sha256(base_path) != args.base_sha256:
        raise ValueError("Expected the original Combined V4 checkpoint")
    cases, audit = load_cases(args)
    by_split = {
        split: [i for i, c in enumerate(cases) if c.split == split] for split in ("train", "dev", "test")
    }
    task_groups, available_train_tasks = select_training_tasks(
        cases,
        by_split["train"],
        args.train_percent,
        args.seed,
    )
    if args.train_percent < 100:
        selected_ids = {index for group in task_groups.values() for index in group}
        by_split["train"] = [index for index in by_split["train"] if index in selected_ids]
    train_ids, dev_ids, test_ids = (by_split[split] for split in ("train", "dev", "test"))
    if not all(by_split.values()):
        raise ValueError("Nonempty train, dev and test sets required")
    if any(cases[i].row["grader_type"] not in args.native_grader for i in train_ids + dev_ids):
        raise ValueError("Training and checkpoint selection require native verifiers")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    if torch.device(args.device).type == "cuda":
        torch.set_float32_matmul_precision("high")

    print(
        json.dumps(
            {
                "stage": "loading_v4",
                "splits": {
                    split: dict(Counter(cases[i].row["source"] for i in ids))
                    for split, ids in by_split.items()
                },
            }
        ),
        flush=True,
    )
    model, tokenizer, max_length = load_combined(args, base_path, trainable=True)
    exact = (
        historical_inputs(args.historical_eval, cases, tokenizer, max_length)
        if args.historical_eval
        else {}
    )
    inputs = []
    for index, case in enumerate(cases):
        inputs.append(exact[index] if index in exact else tokenize_case(case, tokenizer, max_length))
        if index % 4000 == 0:
            print(f"Serialized {index + 1}/{len(cases)} configurations", flush=True)
    labels = torch.tensor([sum(case.rewards) / len(case.rewards) for case in cases], device=args.device)

    def padded(ids):
        return tokenizer.pad(
            {"input_ids": [inputs[i] for i in ids]}, padding=True, return_tensors="pt"
        ).to(args.device)

    @torch.inference_mode()
    def score(ids):
        model.eval()
        scores = torch.zeros(len(cases))
        for start in range(0, len(ids), args.eval_batch_size):
            indexes = ids[start : start + args.eval_batch_size]
            scores[indexes] = model(padded(indexes)).float().cpu()
        return scores

    train_weights = torch.zeros(len(cases), device=args.device)
    train_weights[train_ids] = balanced_weights(cases, train_ids).to(args.device)
    dev_weights = balanced_weights(cases, dev_ids)
    train_pairs, dev_pairs = [], []
    pairs_by_left = defaultdict(list)
    if args.pair_weight:
        _, train_pairs = pairs_for(cases, train_ids)
        _, dev_pairs = pairs_for(cases, dev_ids)
        if not train_pairs or not dev_pairs:
            raise ValueError(
                "Matched training and development pairs required; use --pair-weight 0 for pointwise training"
            )
        train_pair_weights = balanced_weights(cases, [left for left, _ in train_pairs]).tolist()
        dev_pair_weights = balanced_weights(cases, [left for left, _ in dev_pairs])
        for (left, right), weight in zip(train_pairs, train_pair_weights):
            pairs_by_left[left].append((right, weight))
        dev_left, dev_right = map(list, zip(*dev_pairs))
    cpu_labels = labels.cpu()

    def dev_objective(raw):
        probability = raw.sigmoid()
        point = ((probability[dev_ids] - cpu_labels[dev_ids]).square() * dev_weights).sum()
        if not dev_pairs:
            return point.item()
        error = (
            probability[dev_left] - probability[dev_right] - cpu_labels[dev_left] + cpu_labels[dev_right]
        )
        return (point + args.pair_weight * (error.square() * dev_pair_weights).sum()).item()

    baseline = score(dev_ids + test_ids)
    print(json.dumps({"stage": "initial_v4", "dev_objective": dev_objective(baseline)}), flush=True)
    rng = random.Random(args.seed)
    batches = [list(pack_tasks(task_groups.values(), args.batch_size, rng)) for _ in range(args.epochs)]
    steps = sum(map(len, batches))
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.encoder_lr},
            {"params": model.scorer.parameters(), "lr": args.head_lr},
        ],
        weight_decay=0.01,
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.05 * steps), steps)
    model_dir = args.base_model
    settings = {
        "model_dir": str(model_dir),
        "max_length": max_length,
        "max_tools": 10,
        "serialization_version": SERIALIZATION,
        "head_hidden": model.scorer[0].out_features,
        "dropout": model.scorer[2].p,
        "normalize_embedding": model.normalize_embedding,
        "training_version": VERSION,
        "score_kind": "verifier_reward_estimate",
    }

    probes = {}
    history, selected_epoch, best = [], None, math.inf
    checkpoint = args.output / "best_critic.pt"
    for epoch, epoch_batches in enumerate(batches, 1):
        model.train()
        running_loss = 0.0
        for step, indexes in enumerate(epoch_batches, 1):
            positions = {index: pos for pos, index in enumerate(indexes)}
            matched = [
                (positions[i], positions[j], weight) for i in indexes for j, weight in pairs_by_left[i]
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=torch.device(args.device).type == "cuda"
            ):
                raw = model(padded(indexes)).float()
            targets = labels[indexes]
            point = F.binary_cross_entropy_with_logits(raw, targets, reduction="none")
            loss = (point * train_weights[indexes]).sum()
            if matched:
                left, right, weights = zip(*matched)
                p = raw.sigmoid()
                error = p[list(left)] - p[list(right)] - targets[list(left)] + targets[list(right)]
                loss += args.pair_weight * (error.square() * error.new_tensor(weights)).sum()
            loss = loss * len(epoch_batches)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            if not probes:
                for name, param in model.named_parameters():
                    module = name.split(".", 1)[0]
                    if (
                        module not in probes
                        and name.endswith(".bias")
                        and param.grad is not None
                        and param.grad.abs().max() > 0
                    ):
                        probes[module] = (name, param.detach().cpu().clone())
                if set(probes) != {"encoder", "scorer"}:
                    raise RuntimeError("Expected active gradients in both QT modules")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
            if step % 25 == 0:
                print(
                    json.dumps(
                        {
                            "stage": "train",
                            "epoch": epoch,
                            "step": step,
                            "steps": len(epoch_batches),
                            "mean_loss": running_loss / step,
                        }
                    ),
                    flush=True,
                )
        objective = dev_objective(score(dev_ids))
        record = {
            "epoch": epoch,
            "train_loss": running_loss / len(epoch_batches),
            "dev_objective": objective,
        }
        history.append(record)
        if objective < best:
            selected_epoch, best = epoch, objective
            temp = checkpoint.with_suffix(".tmp")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": settings,
                    "epoch": epoch,
                    "hidden_size": model.scorer[0].in_features,
                    "training_version": VERSION,
                    "initial_checkpoint_sha256": args.base_sha256,
                },
                temp,
            )
            temp.replace(checkpoint)
        print(
            json.dumps({"stage": "epoch_complete", **record, "selected_epoch": selected_epoch}),
            flush=True,
        )

    selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model_state_dict"], strict=True)
    del selected
    trained = score(dev_ids + test_ids)
    named_parameters = dict(model.named_parameters())
    changed = {
        module: {
            "tensor": name,
            "max_absolute_update": (named_parameters[name].detach().cpu() - before).abs().max().item(),
        }
        for module, (name, before) in probes.items()
    }
    if any(entry["max_absolute_update"] <= 0 for entry in changed.values()):
        raise RuntimeError("Selected checkpoint must contain both encoder and scorer updates")

    reports = {}
    for split, ids in (("dev", dev_ids), ("test", test_ids)):
        scopes = {
            source: [i for i in ids if cases[i].row["source"] == source]
            for source in sorted({cases[i].row["source"] for i in ids})
        }
        scopes.update(
            {
                f"domain:{domain}": [i for i in ids if cases[i].row["domain"] == domain]
                for domain in args.holdout_domain
                if any(cases[i].row["domain"] == domain for i in ids)
            }
        )
        reports[split] = {
            scope: {
                "combined_v4": evaluate(cases, baseline, cpu_labels, indexes),
                "qt_finetuned": evaluate(cases, trained, cpu_labels, indexes, trained.sigmoid()),
            }
            for scope, indexes in scopes.items()
        }
    data_paths = args.data + args.eval_data + args.exclude_queries
    if args.historical_eval:
        data_paths.append(args.historical_eval)
    metrics = {
        "version": VERSION,
        "base_sha256": args.base_sha256,
        "checkpoint_sha256": file_sha256(checkpoint),
        "selected_epoch": selected_epoch,
        "training_cases": len(train_ids),
        "training_tasks": len(task_groups),
        "training_trials": sum(len(cases[i].rewards) for i in train_ids),
        "available_training_tasks": available_train_tasks,
        "training_task_sha256": sha256(repr(sorted(task_groups)).encode()).hexdigest(),
        "training_matched_pairs": len(train_pairs),
        "historical_exact_inputs": len(exact),
        "training_objective": (
            "source/task-balanced soft-label BCE and matched reward-delta MSE"
            if train_pairs
            else "source/task-balanced soft-label BCE"
        ),
        "selection": (
            "minimum native development reward MSE plus weighted matched reward-delta MSE"
            if dev_pairs
            else "minimum native development reward MSE"
        ),
        "baseline_dev_objective": dev_objective(baseline),
        "selected_dev_objective": best,
        "changed_parameters": changed,
        "history": history,
        "evaluation": reports,
        "data_sha256": {str(p): file_sha256(p) for p in data_paths},
        "excluded": dict(audit),
        "settings": vars(args),
    }
    write_json(args.output / "metrics.json", metrics)
    with (args.output / "test_predictions.jsonl").open("w") as stream:
        for i in test_ids:
            case = cases[i]
            row = {
                "source": case.row["source"],
                "task_id": case.row["task_id"],
                "candidate_id": case.row.get("candidate_id"),
                "rewards": case.rewards,
                "combined_v4": baseline[i].item(),
                "qt_finetuned_raw": trained[i].item(),
                "qt_finetuned_reward": trained[i].sigmoid().item(),
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "stage": "complete",
                "selected_epoch": selected_epoch,
                "checkpoint_sha256": metrics["checkpoint_sha256"],
                "changed_parameters": changed,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--eval-data", type=Path, action="append", default=[])
    parser.add_argument("--historical-eval", type=Path)
    parser.add_argument("--exclude-queries", type=Path, action="append", default=[])
    parser.add_argument("--holdout-domain", action="append", default=[])
    parser.add_argument("--holdout-source", action="append", default=[])
    parser.add_argument("--native-grader", action="append", required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--easyrec-code", type=Path, default=ROOT / "models/easyrec")
    parser.add_argument("--base-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-percent", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=96)
    parser.add_argument("--encoder-lr", type=float, default=2e-6)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--pair-weight", type=float, default=0.5)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_batch_size) < 1:
        parser.error("Batch sizes and epoch count must be positive")
    if not 1 <= args.train_percent <= 100:
        parser.error("--train-percent must be between 1 and 100")
    if min(args.encoder_lr, args.head_lr) <= 0 or args.pair_weight < 0:
        parser.error("Learning rates must be positive and pair weight nonnegative")
    run(args)


if __name__ == "__main__":
    main()
