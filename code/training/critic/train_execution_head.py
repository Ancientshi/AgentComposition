"""Fit and evaluate a true-outcome head on the frozen Combined QT critic."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import re
import sys

import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoTokenizer

from execution_head import ExecutionHead, VERSION, file_sha256

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "models"), str(ROOT / "training/critic/stage1")]
from compact_input import VERSION as SERIALIZATION, serialize
from train_bundle_critic_improved import EasyRecBundleCritic


@dataclass
class Case:
    row: dict
    split: str
    task: tuple[str, str]
    query: str
    model: str
    tools: frozenset[str]
    skills: frozenset[str]
    inventory: dict
    rewards: list[float] = field(default_factory=list)

    @property
    def group(self):
        return self.row["source"], self.task, self.model, self.row["harness"]


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalized_query(query):
    return " ".join(str(query).casefold().split())


def native_token(name, kind):
    if kind == "model" and re.fullmatch(r"<LLM_[^<>\n]+>", name):
        return name
    if kind != "model" and re.fullmatch(r"<<[^<>\n]+>>|<TOOL_[^<>\n]+>", name):
        return name
    slug = re.sub(r"[^a-z0-9._-]+", "-", name.casefold()).strip("-")
    if not slug:
        raise ValueError("Resource name has no identifier: " + name)
    if kind == "model":
        return "<LLM_" + slug + ">"
    return f"<<{kind}_{slug}>>"


def load_cases(args):
    audits = Counter()
    exclusions = {
        normalized_query(row[key])
        for path in args.exclude_queries
        for row in jsonl(path)
        for key in ("query", "original_query", "source_query")
        if row.get(key)
    }
    cases = {}
    seen_trials = set()
    split_assignments = {}
    for path, test_only in [(p, False) for p in args.data] + [(p, True) for p in args.eval_data]:
        for row in jsonl(path):
            source, task_id = row["source"], str(row["task_id"])
            family = row.get("task_namespace") or source
            task = (family, task_id)
            group = str(row.get("split_group") or task_id)
            query = row["query"].strip()
            if not query or not row["harness"] or not row["model"] or not row["grader_type"]:
                raise ValueError(f"Missing pre-run or provenance fields in {path} for {task}")
            if test_only and row.get("split") not in (None, "test"):
                audits["excluded_non_test_rows_in_eval_data"] += 1
                continue
            if test_only or source in args.holdout_source or row["domain"] in args.holdout_domain:
                split = "test"
            elif row.get("split"):
                split = {"valid": "dev", "validation": "dev"}.get(row["split"], row["split"])
            else:
                bucket = int(sha256(f"{args.seed}:{family}:{group}".encode()).hexdigest()[:8], 16) % 100
                split = "test" if bucket < 20 else "dev" if bucket < 35 else "train"
            if split not in {"train", "dev", "test"}:
                raise ValueError(f"Unexpected split {split!r}")
            query_key = normalized_query(query)
            if split != "test" and query_key in exclusions:
                audits["excluded_project_test_query"] += 1
                continue
            if len(row["tools"]) + len(row["skills"]) > 10:
                audits["excluded_over_ten_resources"] += 1
                continue
            for identity in (("task", *task), ("group", family, group), ("query", query_key)):
                prior = split_assignments.setdefault(identity, split)
                if prior != split:
                    raise ValueError(f"Task overlap between {prior} and {split}: {identity}")
            model = row.get("qt_model_token") or native_token(row["model"], "model")
            model_description = row.get("model_description") or row["model"]
            if row["model"] != model:
                model_description = f"{model_description}. Agent harness: {row['harness']}."
            evidence = {model: model_description}
            resources = {}
            for kind in ("tool", "skill"):
                identifiers = []
                for resource in row[kind + "s"]:
                    token = resource.get("qt_token") or native_token(resource["name"], kind)
                    if token in evidence:
                        raise ValueError(f"Duplicate resource {token!r} in {source}/{task_id}")
                    description = resource["description"]
                    evidence[token] = f"Skill: {description}" if kind == "skill" else description
                    identifiers.append(token)
                resources[kind] = frozenset(identifiers)
            reward = float(row["reward"])
            if not math.isfinite(reward) or not 0 <= reward <= 1:
                raise ValueError(f"Invalid outcome in {source}/{task_id}")
            key = (source, task, query, model, row["harness"], resources["tool"], resources["skill"])
            trial_key = (key, str(row["trial_id"]))
            if trial_key in seen_trials:
                raise ValueError(f"Duplicate trial {source}/{task_id}/{row['trial_id']}")
            seen_trials.add(trial_key)
            case = cases.setdefault(
                key,
                Case(row, split, task, query, model, resources["tool"], resources["skill"], evidence),
            )
            if (
                case.inventory != evidence
                or case.split != split
                or case.row["grader_type"] != row["grader_type"]
            ):
                raise ValueError(f"Inconsistent configuration metadata in {source}/{task_id}")
            case.rewards.append(reward)
    return list(cases.values()), audits


def pairs_for(cases, indexes):
    groups = defaultdict(list)
    for i in indexes:
        groups[cases[i].group].append(i)
    pairs = []
    for group in groups.values():
        for i, j in combinations(group, 2):
            a, b = cases[i], cases[j]
            if (a.tools == b.tools and (a.skills < b.skills or b.skills < a.skills)) or (
                a.skills == b.skills and (a.tools < b.tools or b.tools < a.tools)
            ):
                pairs.append((i, j))
    return groups, pairs


def balanced_weights(cases, indices):
    per_task = Counter((cases[i].row["source"], cases[i].task) for i in indices)
    per_source = Counter(source for source, _ in per_task)
    weights = torch.tensor(
        [
            1 / (per_source[cases[i].row["source"]] * per_task[(cases[i].row["source"], cases[i].task)])
            for i in indices
        ]
    )
    return weights / weights.sum()


def load_combined(args, checkpoint_path, *, trainable=False):
    sys.path.insert(0, str(args.easyrec_code))
    from model import Easyrec

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    settings = state["args"]
    if settings["serialization_version"] != SERIALIZATION:
        raise ValueError("Combined checkpoint and serializer versions differ")
    model_dir = args.base_model or Path(settings["model_dir"])
    tokenizer_dir = args.checkpoint_dir / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_dir if tokenizer_dir.is_dir() else model_dir, use_fast=True, local_files_only=True
    )
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    encoder = Easyrec.from_pretrained(model_dir, config=config, local_files_only=True)
    critic = EasyRecBundleCritic(
        encoder,
        config.hidden_size,
        settings["head_hidden"],
        settings["dropout"],
        settings["normalize_embedding"],
    )
    critic.load_state_dict(state["model_state_dict"], strict=True)
    return (
        critic.to(args.device).eval().requires_grad_(trainable),
        tokenizer,
        int(settings["max_length"]),
    )


def tokenize_case(case, tokenizer, max_length):
    candidate = {"llm": case.model, "tools": sorted(case.tools | case.skills)}
    historical_input = case.row.get("baseline_qt_input_text") if case.split == "test" else None
    if historical_input:
        ids = tokenizer.encode(historical_input, add_special_tokens=True)
        if len(ids) > max_length or not all(
            token in historical_input for token in [case.model, *candidate["tools"]]
        ):
            raise ValueError(f"Invalid historical QT input for {case.task}")
        return ids
    return serialize(
        case.query, candidate, {"descriptions": case.inventory}, tokenizer, max_length, max_tools=10
    )[1]


@torch.inference_mode()
def encode_cases(cases, model, tokenizer, max_length, args):
    token_ids = {}
    unique = []
    index = []
    for case in cases:
        ids = tokenize_case(case, tokenizer, max_length)
        key = tuple(ids)
        if key not in token_ids:
            token_ids[key] = len(unique)
            unique.append(ids)
        index.append(token_ids[key])
    print(f"Encoding {len(unique)} distinct inputs for {len(cases)} labeled configurations", flush=True)
    vectors, raw = [], []
    for start in range(0, len(unique), args.encoding_batch):
        batch = tokenizer.pad(
            {"input_ids": unique[start : start + args.encoding_batch]}, padding=True, return_tensors="pt"
        )
        batch = {name: value.to(args.device) for name, value in batch.items()}
        embedding = model.encode(batch)
        vectors.append(embedding.float().cpu())
        raw.append(model.scorer(embedding).squeeze(-1).float().cpu())
        if (start // args.encoding_batch) % 25 == 0:
            print(f"Encoded {min(start + args.encoding_batch, len(unique))}/{len(unique)}", flush=True)
    embeddings, scores = torch.cat(vectors)[index], torch.cat(raw)[index]
    if not torch.isfinite(embeddings).all() or not torch.isfinite(scores).all():
        raise ValueError("Non-finite QT embeddings or scores")
    return embeddings, scores


def evaluate(cases, scores, labels, indexes, probabilities=None):
    if not indexes:
        return None
    groups, pairs = pairs_for(cases, indexes)
    wins = [
        0.5 if scores[i] == scores[j] else float((scores[i] > scores[j]) == (labels[i] > labels[j]))
        for i, j in pairs
        if labels[i] != labels[j]
    ]

    def top1_reward(groups):
        rewards = []
        for group in groups.values():
            if len(group) < 2:
                continue
            best = max(scores[i] for i in group)
            chosen = [labels[i].item() for i in group if scores[i] == best]
            rewards.append(sum(chosen) / len(chosen))
        return sum(rewards) / len(rewards) if rewards else None

    task_groups = defaultdict(list)
    for i in indexes:
        task_groups[cases[i].row["source"], cases[i].task].append(i)
    report = {
        "tasks": len({cases[i].task for i in indexes}),
        "configurations": len(indexes),
        "trials": sum(len(cases[i].rewards) for i in indexes),
        "mean_config_reward": labels[indexes].mean().item(),
        "matched_pairs": len(pairs),
        "non_tied_pairs": len(wins),
        "pair_concordance": sum(wins) / len(wins) if wins else None,
        "top1_reward": top1_reward(groups),
        "within_task_top1_reward": top1_reward(task_groups),
    }
    if probabilities is not None:
        squared, delta = [], []
        for i in indexes:
            p = probabilities[i].item()
            squared.extend((p - y) ** 2 for y in cases[i].rewards)
        for i, j in pairs:
            delta.append(((probabilities[i] - probabilities[j]) - (labels[i] - labels[j])).item() ** 2)
        report.update(
            trial_mse=sum(squared) / len(squared),
            matched_delta_rmse=math.sqrt(sum(delta) / len(delta)) if delta else None,
        )
    return report


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    cases, audit = load_cases(args)
    partitions = {
        split: [i for i, case in enumerate(cases) if case.split == split]
        for split in ("train", "dev", "test")
    }
    if any(not indexes for indexes in partitions.values()):
        raise ValueError("Nonempty train, dev and test partitions required")
    train_ids, dev_ids = partitions["train"], partitions["dev"]
    if any(cases[i].row["grader_type"] not in args.native_grader for i in train_ids + dev_ids):
        raise ValueError(
            "Only explicitly allowlisted native verifiers can be used for fitting and selection"
        )
    print(
        json.dumps(
            {
                "splits": {
                    split: dict(Counter(cases[i].row["source"] for i in indexes))
                    for split, indexes in partitions.items()
                },
                "excluded": dict(audit),
            }
        ),
        flush=True,
    )
    base_checkpoint = args.checkpoint_dir / "best_critic.pt"
    base_sha = file_sha256(base_checkpoint)
    if base_sha != args.base_sha256:
        raise ValueError(f"Combined V4 hash mismatch: {base_sha}")
    args.output.mkdir(parents=True)
    model, tokenizer, max_length = load_combined(args, base_checkpoint)
    embeddings, raw = encode_cases(cases, model, tokenizer, max_length, args)
    # Copy out of inference tensors before training the new head.
    embeddings, raw = embeddings.clone(), raw.clone()
    labels = torch.tensor([sum(c.rewards) / len(c.rewards) for c in cases])
    weights = balanced_weights(cases, train_ids)
    dev_weights = balanced_weights(cases, dev_ids)
    _, train_pairs = pairs_for(cases, train_ids)
    _, dev_pairs = pairs_for(cases, dev_ids)
    pair_left, pair_right = ([i for i, _ in train_pairs], [j for _, j in train_pairs])
    dev_left, dev_right = ([i for i, _ in dev_pairs], [j for _, j in dev_pairs])
    train_pair_weights = balanced_weights(cases, pair_left) if train_pairs else None
    dev_pair_weights = balanced_weights(cases, dev_left) if dev_pairs else None
    head = ExecutionHead(embeddings.shape[1])
    head.embedding_mean.copy_(embeddings[train_ids].mean(0))
    head.embedding_scale.copy_(embeddings[train_ids].std(0, unbiased=False).clamp_min(1e-4))
    head.score_mean.copy_(raw[train_ids].mean())
    head.score_scale.copy_(raw[train_ids].std(unbiased=False).clamp_min(1e-4))
    del model

    def dev_key(logits):
        prob = logits.sigmoid()
        value = ((prob[dev_ids] - labels[dev_ids]).square() * dev_weights).sum()
        if dev_pair_weights is not None:
            delta_errors = (
                (prob[dev_left] - prob[dev_right]) - (labels[dev_left] - labels[dev_right])
            ).square()
            value += args.pair_weight * (delta_errors * dev_pair_weights).sum()
        return value.item()

    # Fit a monotone affine calibration baseline with the same labels.
    def affine_loss():
        loss = F.binary_cross_entropy_with_logits(
            head.calibrated(raw[train_ids]), labels[train_ids], reduction="none"
        )
        return (loss * weights).sum()

    affine = torch.optim.LBFGS(
        [head.log_slope, head.intercept], max_iter=60, line_search_fn="strong_wolfe"
    )

    def closure():
        affine.zero_grad()
        loss = affine_loss()
        loss.backward()
        return loss

    affine.step(closure)
    baseline = head.calibrated(raw).detach()
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0)
    history = []
    best_key, best_epoch, best_state = math.inf, None, None
    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad()
        train_logits = head(embeddings, raw)
        outcomes = F.binary_cross_entropy_with_logits(
            train_logits[train_ids], labels[train_ids], reduction="none"
        )
        loss = (outcomes * weights).sum() + args.l2 * head.residual.weight.square().sum()
        if train_pair_weights is not None:
            p = train_logits.sigmoid()
            delta_errors = (
                (p[pair_left] - p[pair_right]) - (labels[pair_left] - labels[pair_right])
            ).square()
            loss += args.pair_weight * (delta_errors * train_pair_weights).sum()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            key = dev_key(head(embeddings, raw))
        if not math.isfinite(key):
            raise ValueError("Non-finite validation objective")
        history.append({"epoch": epoch, "train_loss": loss.item(), "dev_objective": key})
        if key < best_key:
            best_key, best_epoch = key, epoch
            best_state = {name: value.detach().clone() for name, value in head.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break

    head.load_state_dict(best_state)
    learned = head(embeddings, raw).detach()
    checkpoint = args.output / "qt_execution_head.pt"
    torch.save(
        {
            "version": VERSION,
            "base_sha256": base_sha,
            "embedding_size": embeddings.shape[1],
            "epoch": best_epoch,
            "head": best_state,
        },
        checkpoint,
    )
    reports = {}
    for split in ("dev", "test"):
        indexes = partitions[split]
        scopes = {"all": indexes}
        scopes.update(
            {
                source: [i for i in indexes if cases[i].row["source"] == source]
                for source in sorted({cases[i].row["source"] for i in indexes})
            }
        )
        scopes.update(
            {
                "domain:" + domain: [i for i in indexes if cases[i].row["domain"] == domain]
                for domain in args.holdout_domain
            }
        )
        reports[split] = {
            scope: {
                "combined_v4": evaluate(cases, raw, labels, ids),
                "calibrated_v4": evaluate(cases, baseline, labels, ids, baseline.sigmoid()),
                "qt_execution": evaluate(cases, learned, labels, ids, learned.sigmoid()),
            }
            for scope, ids in scopes.items()
        }
    metrics = {
        "version": VERSION,
        "serialization": SERIALIZATION,
        "base_sha256": base_sha,
        "adapter_sha256": file_sha256(checkpoint),
        "selected_epoch": best_epoch,
        "baseline_dev_objective": dev_key(baseline),
        "selected_dev_objective": best_key,
        "data_sha256": {
            str(p): file_sha256(p) for p in args.data + args.eval_data + args.exclude_queries
        },
        "split_counts": {
            name: dict(Counter(cases[i].row["source"] for i in ids)) for name, ids in partitions.items()
        },
        "train_trials": sum(len(cases[i].rewards) for i in train_ids),
        "train_tasks": len({cases[i].task for i in train_ids}),
        "train_matched_pairs": len(train_pairs),
        "excluded": dict(audit),
        "settings": {
            k: v for k, v in vars(args).items() if k not in {"data", "eval_data", "exclude_queries"}
        },
        "history": history,
        "evaluation": reports,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str, allow_nan=False) + "\n"
    )
    with (args.output / "predictions.jsonl").open("w") as stream:
        for split, indexes in partitions.items():
            for i in indexes:
                case = cases[i]
                row = {
                    "source": case.row["source"],
                    "task_id": case.row["task_id"],
                    "split": split,
                    "candidate_id": case.row.get("candidate_id"),
                    "domain": case.row["domain"],
                    "grader_type": case.row["grader_type"],
                    "model": case.model,
                    "harness": case.row["harness"],
                    "tools": sorted(case.tools),
                    "skills": sorted(case.skills),
                    "trial_rewards": case.rewards,
                    "combined_v4": raw[i].item(),
                    "calibrated_v4": baseline[i].sigmoid().item(),
                    "qt_execution": learned[i].sigmoid().item(),
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "complete": True,
                "epoch": best_epoch,
                "baseline_dev": dev_key(baseline),
                "selected_dev": best_key,
                "report": str(args.output / "metrics.json"),
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--eval-data", type=Path, action="append", default=[])
    parser.add_argument("--exclude-queries", type=Path, action="append", default=[])
    parser.add_argument("--holdout-source", action="append", default=[])
    parser.add_argument("--holdout-domain", action="append", default=[])
    parser.add_argument("--native-grader", action="append", required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--base-sha256", required=True)
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--easyrec-code", type=Path, default=ROOT / "models/easyrec")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--encoding-batch", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--l2", type=float, default=0.5)
    parser.add_argument("--pair-weight", type=float, default=0.5)
    args = parser.parse_args()
    if (
        min(args.epochs, args.patience, args.encoding_batch) < 1
        or args.lr <= 0
        or min(args.l2, args.pair_weight) < 0
    ):
        parser.error(
            "Training counts must be positive, learning rate positive and loss weights nonnegative"
        )
    train(args)


if __name__ == "__main__":
    main()
