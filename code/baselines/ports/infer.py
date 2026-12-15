#!/usr/bin/env python3
"""Rank the full shared tool catalog for each query with a trained PORTS encoder.

Inference reads only case IDs and query text. References remain in the external
evaluation manifest, never inside retrieval scoring or selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.generator.compact_context import query_key
from baselines.ports.prepare import write_json
from baselines.ports.train import sha


def checkpoint_fingerprint(directory):
    """Hash actual encoder/tokenizer bytes; optimizer/RNG state is not inference input."""
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("Inference requires a local checkpoint directory")
    paths = sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and p.name != "training_state.pt" and not p.name.startswith(".")
    )
    if not any(p.suffix == ".safetensors" or p.name.startswith("pytorch_model") for p in paths):
        raise ValueError("Checkpoint contains no encoder weights")
    hashes = {str(p.relative_to(directory)): sha(p) for p in paths}
    fingerprint = hashlib.sha256(
        json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return fingerprint, hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True, help="Tool ranking JSONL output")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--allow-download", action="store_true")
    args = p.parse_args()
    if args.top_k < 1:
        p.error("top-k must be positive")
    import torch
    from baselines.ports.modeling import Retriever

    catalog = json.loads(Path(args.catalog).read_text())
    catalog = [x for x in catalog if x["canonical_id"] != "EMPTY"]
    if not catalog:
        raise ValueError("Empty functional catalog")
    if len({x["canonical_id"] for x in catalog}) != len(catalog):
        raise ValueError("Duplicate catalog IDs")
    cases = {}
    with Path(args.manifest).open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            query = query_key(row["query"])
            if not query:
                raise ValueError("Empty query")
            if query not in cases:
                cases[query] = {
                    "query": query,
                    "case_id": row.get("case_id") or hashlib.sha256(query.encode()).hexdigest(),
                    "qid": row.get("qid"),
                }
    cases = list(cases.values())
    if not cases:
        raise ValueError("Empty manifest")
    if len({x["case_id"] for x in cases}) != len(cases):
        raise ValueError("Duplicate case IDs")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("Inference output exists; use a new file to preserve provenance")
    config_path = Path(args.checkpoint) / "ports_config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
        if config["encoder_max_length"] != args.max_length:
            raise ValueError("Inference encoder length differs from training")
        if config["source_hashes"]["catalog.json"] != sha(args.catalog):
            raise ValueError("Inference catalog differs from training")
    fingerprint, checkpoint_files = checkpoint_fingerprint(args.checkpoint)
    model = Retriever(args.checkpoint, args.device, args.max_length, not args.allow_download)
    started = time.time()
    documents = [x["documentation"] for x in catalog]
    corpus = model.embed(documents, args.batch_size, args.device)
    model.eval()
    rankings = []
    with torch.no_grad():
        for start in range(0, len(cases), args.batch_size):
            batch = cases[start : start + args.batch_size]
            q = model([x["query"] for x in batch])
            scores = q @ corpus.T
            # Stable tie order follows the frozen catalog order.
            indices = torch.argsort(scores, dim=-1, descending=True, stable=True)[
                :, : min(args.top_k, len(catalog))
            ]
            for i, case in enumerate(batch):
                tools = [
                    {
                        "rank": rank + 1,
                        "canonical_id": catalog[j]["canonical_id"],
                        "output_token": catalog[j]["output_token"],
                        "score": float(scores[i, j]),
                    }
                    for rank, j in enumerate(indices[i].tolist())
                ]
                rankings.append(
                    dict(
                        case,
                        ok=True,
                        method="PORTS-Adapted",
                        tools=tools,
                        tool_tokens=[x["output_token"] for x in tools],
                    )
                )
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rankings))
    temporary.replace(output)
    write_json(
        output.with_suffix(".metadata.json"),
        {
            "schema": "ports_tool_rankings_v1",
            "method": "PORTS-Adapted",
            "arguments": vars(args),
            "input_hashes": {str(Path(x).resolve()): sha(x) for x in (args.catalog, args.manifest)},
            "checkpoint_config": json.loads(config_path.read_text()) if config_path.exists() else None,
            "checkpoint_fingerprint": fingerprint,
            "checkpoint_files_sha256": checkpoint_files,
            "encoder_protocol": {
                "pooling": "cls_normalized",
                "max_length": args.max_length,
                "query_prefix": "",
                "similarity": "cosine",
                "tie_order": "frozen_catalog_order",
            },
            "output_sha256": sha(output),
            "num_cases": len(cases),
            "catalog_size": len(catalog),
            "elapsed_seconds": time.time() - started,
            "inference_uses_reference_labels": False,
            "pairing": "common evaluation pairs one validation-selected tool set with frozen CF Top10",
        },
    )
    print(json.dumps({"output": str(output), "num_cases": len(cases), "seconds": time.time() - started}))


if __name__ == "__main__":
    main()
