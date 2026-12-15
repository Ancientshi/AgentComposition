#!/usr/bin/env python3
"""Train PORTS-Adapted on every normal-split query-tool positive."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.ports.prepare import write_json

UPSTREAM = {
    "repository": "https://github.com/disi-unibo-nlp/ports",
    "commit": "d6a4363f89e2160eadc97cc16e58765053458426",
    "paper": "https://aclanthology.org/2025.emnlp-main.507.pdf",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resume_negative_state(state, refresh_every, allow_refresh=False):
    """Reject legacy checkpoints that cannot restore the active negative cache."""
    if "negatives" in state and "last_refresh" in state:
        return state["negatives"], state["last_refresh"], False
    if not allow_refresh:
        raise ValueError(
            "Checkpoint lacks negatives/last_refresh: exact continuation is impossible. "
            "Use --allow-refresh-on-resume only if an extra refresh is explicitly accepted."
        )
    return None, state["step"] - state["step"] % refresh_every, True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--encoder-path", required=True)
    p.add_argument("--teacher-path", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--encoder-device", default="cuda:0")
    p.add_argument("--teacher-device", default="cuda:0")
    p.add_argument(
        "--embedding-devices",
        nargs="+",
        help="Eval encoding devices, primary encoder first; whole batches split across devices",
    )
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--gradient-accumulation", type=int, default=1)
    p.add_argument("--embedding-batch-size", type=int, default=64)
    p.add_argument("--teacher-batch-size", type=int, default=4)
    p.add_argument("--hard-negatives", type=int, default=3)
    p.add_argument(
        "--refresh-every",
        type=int,
        default=50,
        help="Optimizer steps between corpus and hard-negative refreshes",
    )
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--preference-weight", type=float, default=0.3)
    p.add_argument("--encoder-max-length", type=int, default=512)
    p.add_argument("--teacher-max-length", type=int, default=1024)
    p.add_argument("--teacher-query-budget", type=int, default=512)
    p.add_argument("--teacher-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--teacher-load-in-4bit", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", help="Explicit saved checkpoint_epoch_N directory")
    p.add_argument(
        "--allow-refresh-on-resume",
        action="store_true",
        help="Explicitly accept a new hard-negative refresh for a legacy incomplete checkpoint",
    )
    p.add_argument("--allow-download", action="store_true")
    args = p.parse_args()
    for key in (
        "epochs",
        "batch_size",
        "gradient_accumulation",
        "embedding_batch_size",
        "teacher_batch_size",
        "hard_negatives",
        "refresh_every",
    ):
        if getattr(args, key) < 1:
            p.error(f"{key} must be positive")
    import torch
    from transformers import get_cosine_schedule_with_warmup
    from baselines.ports.modeling import Retriever, FrozenTeacher, ports_loss, hard_negative_indices

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "training_provenance.json").exists() and not args.resume:
        raise FileExistsError("Training already started; choose a new directory or explicitly resume")
    data = Path(args.data_dir)
    catalog = json.loads((data / "catalog.json").read_text())
    rows = [json.loads(x) for x in (data / "train_pairs.jsonl").read_text().splitlines() if x.strip()]
    preparation = json.loads((data / "preparation.json").read_text())
    for name, expected in preparation["output_hashes"].items():
        if sha(data / name) != expected:
            raise ValueError(f"Prepared data hash mismatch: {name}")
    if not rows:
        raise ValueError("Empty training set")
    id_to_index = {x["canonical_id"]: i for i, x in enumerate(catalog)}
    documents = [x["documentation"] for x in catalog]
    unique_query_rows = list({x["query"]: x for x in rows}.values())
    query_index = {x["query"]: i for i, x in enumerate(unique_query_rows)}
    model = Retriever(
        args.resume or args.encoder_path,
        args.encoder_device,
        args.encoder_max_length,
        not args.allow_download,
    )
    if args.embedding_devices:
        model.set_embedding_devices(args.embedding_devices)
    teacher = FrozenTeacher(
        args.teacher_path,
        args.teacher_device,
        out / "teacher_cache.sqlite",
        args.teacher_max_length,
        args.teacher_query_budget,
        args.teacher_batch_size,
        args.teacher_dtype,
        not args.allow_download,
        args.teacher_load_in_4bit,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    microbatches = math.ceil(len(rows) / args.batch_size)
    steps_per_epoch = math.ceil(microbatches / args.gradient_accumulation)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=steps_per_epoch * args.epochs
    )
    epoch_start, global_step = 0, 0
    source_hashes = {
        name: sha(data / name) for name in ("catalog.json", "train_pairs.jsonl", "preparation.json")
    }
    run_config = {
        k: v
        for k, v in vars(args).items()
        if k not in ("resume", "output_dir", "embedding_devices", "allow_refresh_on_resume")
    }
    provenance = {
        "schema": "ports_agentselect_training_v1",
        "method": "PORTS-Adapted",
        "upstream": UPSTREAM,
        "arguments": vars(args),
        "source_hashes": source_hashes,
        "code_hashes": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        "teacher_identity": teacher.identity,
        "teacher_identity_hash": teacher.identity_hash,
        "training_instances": len(rows),
        "unique_queries": len(unique_query_rows),
        "max_optimizer_steps": steps_per_epoch * args.epochs,
        "loss": "KL(P_retriever || Q_teacher) + lambda * sum_neg -log sigmoid(log odds_pos - log odds_neg)",
        "kl_implementation_note": "Paper Eq.3 direction; public loss_functions.compute_loss evaluates the opposite KL despite its docstring.",
        "target_adaptation": "Observed canonical tool identifier only; AgentSelect configuration labels contain no invocation arguments.",
        "pooling": "shared encoder, CLS then L2 normalization; no BGE instruction prefix",
        "negative_policy": "closest current-encoder tools excluding all known positives for same training query",
        "context_policy": "encoder right truncation at declared cap; teacher target preserved, query then document truncations counted",
        "test_used_in_training": False,
        "validation_used_in_training": False,
    }
    negatives, last_refresh = None, -args.refresh_every
    if args.resume:
        state = torch.load(
            Path(args.resume) / "training_state.pt", map_location="cpu", weights_only=False
        )
        if state["source_hashes"] != source_hashes or state["run_config"] != run_config:
            raise ValueError("Resume data or training configuration differs")
        negatives, last_refresh, extra_refresh = resume_negative_state(
            state, args.refresh_every, args.allow_refresh_on_resume
        )
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        epoch_start, global_step = state["epoch"], state["step"]
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        write_json(
            out / f"resume_step_{global_step}_{time.time_ns()}.json",
            {
                "checkpoint": str(Path(args.resume).resolve()),
                "step": global_step,
                "checkpoint_state_sha256": sha(Path(args.resume) / "training_state.pt"),
                "embedding_devices": args.embedding_devices or [args.encoder_device],
                "extra_negative_refresh": extra_refresh,
                "exact_negative_state_restored": not extra_refresh,
                "extra_refresh_step": global_step if extra_refresh else None,
                "next_scheduled_refresh": last_refresh + args.refresh_every,
                "code_hashes": provenance["code_hashes"],
                "source_hashes": source_hashes,
                "run_config": run_config,
            },
        )
    else:
        write_json(out / "training_provenance.json", provenance)
    started = time.time()
    with (out / "training_log.jsonl").open("a", buffering=1) as log:
        for epoch in range(epoch_start, args.epochs):
            order = list(range(len(rows)))
            random.shuffle(order)
            for micro in range(microbatches):
                if negatives is None or (
                    global_step - last_refresh >= args.refresh_every
                    and micro % args.gradient_accumulation == 0
                ):
                    begin = time.time()
                    print(
                        json.dumps(
                            {"event": "refresh_started", "epoch": epoch + 1, "step": global_step}
                        ),
                        flush=True,
                    )
                    corpus_embeddings = model.embed(
                        documents, args.embedding_batch_size, args.encoder_device
                    )
                    qemb = model.embed(
                        [x["query"] for x in unique_query_rows],
                        args.embedding_batch_size,
                        args.encoder_device,
                    )
                    negatives = []
                    for i in range(0, len(unique_query_rows), args.embedding_batch_size):
                        negatives.extend(
                            hard_negative_indices(
                                qemb[i : i + args.embedding_batch_size],
                                corpus_embeddings,
                                unique_query_rows[i : i + args.embedding_batch_size],
                                id_to_index,
                                args.hard_negatives,
                            )
                        )
                    del corpus_embeddings, qemb
                    # An explicitly accepted legacy resume may add a refresh
                    # between scheduled boundaries. Keep the original global
                    # anchor (e.g. 6837 extra, then 6850, 6900, ...).
                    last_refresh = global_step - global_step % args.refresh_every
                    print(
                        json.dumps(
                            {
                                "event": "refresh_finished",
                                "step": global_step,
                                "seconds": time.time() - begin,
                            }
                        ),
                        flush=True,
                    )
                batch = [rows[j] for j in order[micro * args.batch_size : (micro + 1) * args.batch_size]]
                candidate_indices = [
                    [id_to_index[x["positive_id"]]] + negatives[query_index[x["query"]]] for x in batch
                ]
                flat_docs = [documents[j] for indices in candidate_indices for j in indices]
                flat_queries = [x["query"] for x in batch for _ in range(args.hard_negatives + 1)]
                flat_targets = [
                    x["teacher_target"] for x in batch for _ in range(args.hard_negatives + 1)
                ]
                teacher_scores = torch.tensor(
                    teacher.score(flat_queries, flat_docs, flat_targets), device=args.encoder_device
                ).reshape(len(batch), -1)
                model.train()
                q_embeddings = model([x["query"] for x in batch])
                d_embeddings = model(flat_docs).reshape(len(batch), args.hard_negatives + 1, -1)
                similarity = torch.einsum("bd,bnd->bn", q_embeddings, d_embeddings)
                loss, parts = ports_loss(
                    similarity, teacher_scores, args.gamma, args.beta, args.preference_weight
                )
                # Last accumulation window may contain fewer microbatches.
                group_start = (micro // args.gradient_accumulation) * args.gradient_accumulation
                group_size = min(args.gradient_accumulation, microbatches - group_start)
                (loss / group_size).backward()
                if (micro + 1) % args.gradient_accumulation == 0 or micro + 1 == microbatches:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    record = {
                        "epoch": epoch + 1,
                        "step": global_step,
                        "microbatch": micro + 1,
                        "loss": float(loss.detach()),
                        **parts,
                        "lr": scheduler.get_last_lr()[0],
                        "elapsed_seconds": time.time() - started,
                        "teacher": dict(teacher.stats),
                    }
                    log.write(json.dumps(record) + "\n")
                    if global_step % 10 == 0 or global_step == 1:
                        print(json.dumps(record), flush=True)
                        write_json(out / "status.json", dict(record, status="training"))
            ckpt = out / f"checkpoint_epoch_{epoch + 1}"
            model.save(ckpt)
            torch.save(
                {
                    "epoch": epoch + 1,
                    "step": global_step,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "source_hashes": source_hashes,
                    "run_config": run_config,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "python_rng": random.getstate(),
                    "negatives": negatives,
                    "last_refresh": last_refresh,
                },
                ckpt / "training_state.pt",
            )
            write_json(
                ckpt / "ports_config.json",
                {
                    "epoch": epoch + 1,
                    "step": global_step,
                    "encoder_max_length": args.encoder_max_length,
                    "pooling": "cls_normalized",
                    "source_hashes": source_hashes,
                    "teacher_stats": teacher.stats,
                },
            )
            print(json.dumps({"event": "epoch_saved", "checkpoint": str(ckpt)}), flush=True)
    write_json(
        out / "status.json",
        {
            "status": "completed",
            "epochs": args.epochs,
            "step": global_step,
            "elapsed_seconds": time.time() - started,
            "teacher_stats": teacher.stats,
        },
    )


if __name__ == "__main__":
    main()
