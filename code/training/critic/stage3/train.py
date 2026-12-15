"""Fine-tune the Stage 2 scalar critic on AgentSelect-Exec.

Provide train.jsonl, dev.jsonl and label-free test_inputs.jsonl in --data.
Each line describes one candidate with query_id, candidate_id, query, llm
(<LLM_...>), tools (1–6 unique tokens) and inventory.descriptions (a map
from each selected token to its text). Train and dev require reward in [0, 1]
equal to the recorded 0–10 judge score divided by ten. Optional rubric
subscores use completion (4), correctness (4) and constraints (2).

An optional contexts.jsonl maps each sample_id to its original query. The
released anonymous score summaries omit the text needed to train this model.
"""

import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
import re
from statistics import fmean
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from agentcomposition.paths import EASYREC_MODEL

VERSION = "agentselect-exec-scalar-stage3"
LABELS = {
    "reward",
    "rubric",
    "total",
    "completion",
    "correctness",
    "constraints",
    "target",
    "gold",
    "execution_quality",
    "scores",
    "score",
    "label",
}
SPLITS = {"train": "train.jsonl", "dev": "dev.jsonl", "heldout_inputs": "test_inputs.jsonl"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def check_reward(row):
    def valid(value, limit):
        return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= limit

    reward = row.get("reward")
    if not valid(reward, 1):
        raise ValueError("Expected a normalized reward in [0, 1]")
    rubric = row.get("rubric") or {}
    total = rubric.get("total", reward * 10)
    if not valid(total, 10) or not math.isclose(total, reward * 10, abs_tol=1e-6):
        raise ValueError("Rubric total must equal ten times the normalized reward")
    parts = []
    for name, limit in (("completion", 4), ("correctness", 4), ("constraints", 2)):
        if name in rubric:
            if not valid(rubric[name], limit):
                raise ValueError(f"Invalid {name} subscore")
            parts.append(rubric[name])
    if len(parts) == 3 and not math.isclose(sum(parts), total, abs_tol=1e-6):
        raise ValueError("Rubric subscores do not add up to the total")


def check_candidate(row):
    llm, tools, inventory = row["llm"], row["tools"], row["inventory"]
    if (
        not re.fullmatch(r"<LLM_[^<>\r\n]+>", llm)
        or not isinstance(tools, list)
        or not 1 <= len(tools) <= 6
        or len(set(tools)) != len(tools)
    ):
        raise ValueError("Expected one backbone and 1–6 distinct tools")
    for token in [llm, *tools]:
        text = inventory["descriptions"].get(token)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Missing a selected resource description")
    if row.get("scoring_llm", llm) != llm:
        raise ValueError("Recorded scoring backbone differs from the candidate")
    if "catalog_policy" in row:
        policy = row["catalog_policy"]
        payload = json.dumps(
            inventory, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        if (
            row.get("scoring_llm_basis") != "actual_catalog_if_available"
            or policy["chosen_llm"] != llm
            or policy["result_inventory_sha256"] != hashlib.sha256(payload.encode()).hexdigest()
        ):
            raise ValueError("Catalog policy or inventory digest differs from the recorded input")


def load_splits(data):
    """Group candidates for query-balanced updates and check holdout isolation."""
    contexts = {}
    hashes = {}
    context_path = data / "contexts.jsonl"
    if context_path.is_file():
        hashes["contexts"] = sha(context_path)
        for row in rows(context_path):
            key = row["sample_id"]
            if key in contexts or LABELS.intersection(row):
                raise ValueError("Contexts must be unique and label-free")
            contexts[key] = row["query"]

    splits, audit = {}, {}
    seen_ids, seen_text = set(), set()
    for name, filename in SPLITS.items():
        path = data / filename
        hashes[name] = sha(path)
        groups, bindings = defaultdict(list), {}
        ids, texts, candidates = set(), set(), set()
        for row in rows(path):
            if name == "heldout_inputs":
                if LABELS.intersection(row):
                    raise ValueError("Test inputs must be label-free")
            else:
                check_reward(row)
            check_candidate(row)
            query_id, candidate = row["query_id"], row["candidate_id"]
            group = row.get("comparison_group_id", query_id)
            canonical = row.get("query_group_id", query_id)
            qid = row.get("qid", query_id)
            variant = row.get("query_variant_id", query_id)
            query = row["query"]
            keys = (query_id, group, canonical, qid, variant)
            if any(k is None or not str(k).strip() for k in (*keys, candidate)) or not query.strip():
                raise ValueError(f"Missing query or candidate identity in {filename}")
            if context_path.is_file() and contexts.get(variant) != query:
                raise ValueError(f"Original query mismatch in {filename}")
            binding = (canonical, qid, query)
            if bindings.setdefault(group, binding) != binding or (group, candidate) in candidates:
                raise ValueError(f"Mixed queries or repeated candidate in {filename}")
            candidates.add((group, candidate))
            ids.update(map(str, keys))
            texts.add(" ".join(query.split()))
            groups[group].append(row)
        if not groups or ids & seen_ids or texts & seen_text:
            raise ValueError(f"Empty split or cross-split query overlap in {filename}")
        seen_ids.update(ids)
        seen_text.update(texts)
        audit[name] = {
            "queries": len({x[0] for x in bindings.values()}),
            "comparison_groups": len(groups),
            "configurations": len(candidates),
        }
        if name == "train":
            pairs = sum(
                a["reward"] != b["reward"]
                for group in groups.values()
                for a, b in combinations(group, 2)
            )
            if not pairs:
                raise ValueError("Training needs at least one non-tied within-query pair")
            audit[name]["preference_pairs"] = pairs
        elif name == "dev" and not any(len(group) >= 2 for group in groups.values()):
            raise ValueError("No comparable development groups")
        if name != "heldout_inputs":
            splits[name] = groups
    return splits, audit, hashes


def encode_groups(groups, tokenizer, serialize):
    cases = defaultdict(list)
    for group in groups.values():
        tokens = []
        for row in group:
            candidate = {"llm": row["llm"], "tools": sorted(row["tools"])}
            _, ids, _ = serialize(row["query"], candidate, row["inventory"], tokenizer, 512)
            tokens.append(ids)
        rewards = [row["reward"] for row in group]
        pairs = [
            (i, j) if rewards[i] > rewards[j] else (j, i)
            for i, j in combinations(range(len(group)), 2)
            if rewards[i] != rewards[j]
        ]
        first = group[0]
        cases[first.get("query_group_id", first["query_id"])].append((tokens, rewards, pairs))
    return cases


def objective(logits, rewards, pairs):
    """Equal-weight pointwise and preference losses within one candidate pool."""
    import torch
    from torch.nn import functional as F

    regression = F.smooth_l1_loss(logits.sigmoid(), logits.new_tensor(rewards), beta=0.1)
    if not pairs:
        return regression
    better, worse = torch.tensor(pairs, device=logits.device).T
    return regression + F.softplus(0.1 - (logits[better] - logits[worse])).mean()


def train(args, splits, audit, hashes):
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer

    sys.path[:0] = [
        str(ROOT / "models"),
        str(ROOT / "models/easyrec"),
        str(ROOT / "training/critic/stage1"),
    ]
    import compact_input
    from model import Easyrec
    from train_bundle_critic_improved import EasyRecBundleCritic

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Stage 3 training requires a CUDA device with bfloat16 support")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose an empty Stage 3 output directory")

    initial_hash = sha(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_args = dict(checkpoint["args"])
    if model_args.get("serialization_version", compact_input.VERSION) != compact_input.VERSION:
        raise ValueError("The checkpoint and compact serializer are incompatible")
    config = AutoConfig.from_pretrained(args.base_model, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    encoder = Easyrec.from_pretrained(args.base_model, config=config, local_files_only=True)
    model = EasyRecBundleCritic(
        encoder,
        config.hidden_size,
        model_args["head_hidden"],
        model_args["dropout"],
        model_args["normalize_embedding"],
    ).cuda()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    del checkpoint
    model.requires_grad_(True)
    model_args.update(
        model_dir=str(args.base_model),
        max_length=512,
        epochs=args.epochs,
        seed=args.seed,
        encoder_lr=args.encoder_lr,
        head_lr=args.head_lr,
        batch=args.batch_size,
        query_batch=args.query_batch,
        grad_accum=1,
        serialization_version=compact_input.VERSION,
        training_version=VERSION,
    )
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.encoder_lr},
            {"params": model.scorer.parameters(), "lr": args.head_lr},
        ],
        weight_decay=0.01,
    )
    fit, dev = (encode_groups(splits[k], tokenizer, compact_input.serialize) for k in ("train", "dev"))

    def group_loss(case):
        ids, rewards, pairs = case
        chunks = []
        for start in range(0, len(ids), args.batch_size):
            batch = tokenizer.pad(
                {"input_ids": ids[start : start + args.batch_size]}, padding=True, return_tensors="pt"
            ).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16 if model.training else torch.float16):
                chunks.append(model(batch).reshape(-1).float())
        loss = objective(torch.cat(chunks), rewards, pairs)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite Stage 3 loss")
        return loss

    @torch.inference_mode()
    def validate():
        model.eval()
        losses = []
        for groups in dev.values():
            comparable = [float(group_loss(case)) for case in groups if len(case[0]) >= 2]
            if comparable:
                losses.append(fmean(comparable))
        return {"validation_loss": fmean(losses)}

    protocol = {
        "version": VERSION,
        "initial_checkpoint_sha256": initial_hash,
        "data_sha256": hashes,
        "split_audit": audit,
        "driver_sha256": sha(Path(__file__)),
        "serializer_sha256": sha(Path(compact_input.__file__)),
        "critic_code_sha256": sha(ROOT / "models/train_bundle_critic_improved.py"),
        "easyrec_code_sha256": sha(ROOT / "models/easyrec/model.py"),
        "encoder_config_sha256": sha(args.base_model / "config.json"),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "epochs": args.epochs,
        "seed": args.seed,
        "query_batch": args.query_batch,
        "candidate_batch": args.batch_size,
        "encoder_lr": args.encoder_lr,
        "head_lr": args.head_lr,
        "precision": "BF16 training, FP16 validation, FP32 loss",
        "loss": "SmoothL1(sigmoid(logit), reward, beta=0.1) + mean softplus(0.1 - preferred logit gap)",
        "weighting": "Average groups per query, then queries per batch",
        "selection": "Earliest trained epoch with minimum development loss",
        "heldout_labels_loaded": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "training_protocol.json"
    write_json(protocol_path, protocol)
    metadata = {"training_protocol_sha256": sha(protocol_path), "heldout_labels_loaded": False}
    history = [{"epoch": 0, "internal_dev": validate()}]
    best_loss = math.inf
    best_epoch = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        queries = list(fit)
        random.Random(args.seed + epoch).shuffle(queries)
        losses = []
        for offset in range(0, len(queries), args.query_batch):
            batch = queries[offset : offset + args.query_batch]
            optimizer.zero_grad(set_to_none=True)
            for query in batch:
                for case in fit[query]:
                    loss = group_loss(case)
                    (loss / (len(batch) * len(fit[query]))).backward()
                    losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        metrics = validate()
        history.append(
            {"epoch": epoch, "mean_training_group_loss": fmean(losses), "internal_dev": metrics}
        )
        if metrics["validation_loss"] < best_loss:
            best_loss, best_epoch = metrics["validation_loss"], epoch
            temporary = args.output / "best_critic.pt.tmp"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": model_args,
                    "epoch": epoch,
                    "training_version": VERSION,
                    "initial_checkpoint_sha256": initial_hash,
                    **metadata,
                },
                temporary,
            )
            temporary.replace(args.output / "best_critic.pt")
        write_json(args.output / "history.json", history)
        print(json.dumps(history[-1]), flush=True)
    write_json(
        args.output / "COMPLETE.json",
        {
            "version": VERSION,
            "selected_epoch": best_epoch,
            "checkpoint_sha256": sha(args.output / "best_critic.pt"),
            "heldout_inputs_sha256": hashes["heldout_inputs"],
            **metadata,
        },
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/critic_stage3")
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "checkpoints/bundle_critic_reference_v4/best_critic.pt"
    )
    parser.add_argument("--base-model", type=Path, default=EASYREC_MODEL)
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/bundle_critic_execution")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query-batch", type=int, default=4, help="Queries per optimizer step")
    parser.add_argument("--batch-size", type=int, default=16, help="Candidates per encoder forward pass")
    parser.add_argument("--encoder-lr", type=float, default=2e-6)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument(
        "--check-data", action="store_true", help="Validate data only. No model or GPU needed."
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.query_batch) < 1:
        parser.error("Epochs and both batch sizes must be positive")
    splits, audit, hashes = load_splits(args.data)
    print(json.dumps({"split_audit": audit, "data_sha256": hashes}, indent=2), flush=True)
    if not args.check_data:
        train(args, splits, audit, hashes)


if __name__ == "__main__":
    main()
