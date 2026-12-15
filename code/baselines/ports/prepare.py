#!/usr/bin/env python3
"""Create train-only PORTS positives from AgentSelect's normal training split."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.toolgen.prepare import (
    build_catalog,
    build_retrieval_training,
    check_splits,
    read_jsonl,
    sha256_file,
)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare(catalog_path, train_path, validation_path, test_path, output_dir):
    paths = [Path(p) for p in (catalog_path, train_path, validation_path, test_path)]
    catalog_raw = json.loads(paths[0].read_text())
    catalog = catalog_raw if isinstance(catalog_raw, list) else build_catalog(catalog_raw)
    catalog = [x for x in catalog if x["canonical_id"] != "EMPTY"]
    ids = [x["canonical_id"] for x in catalog]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Catalog identifiers must be unique and nonempty")
    for x in catalog:
        for key in ("canonical_id", "output_token", "documentation"):
            if not isinstance(x.get(key), str) or not x[key].strip():
                raise ValueError(f"Catalog entry lacks {key}")
    splits = {name: read_jsonl(path) for name, path in zip(("train", "validation", "test"), paths[1:])}
    split_checks = check_splits(splits)
    # Existing helper consumes only training labels; no held-out labels enter positives.
    # Its atomic metadata is used for parsing compatibility, never added to the teacher.
    helper_catalog = [dict(x, atomic_token=x.get("atomic_token", x["canonical_id"])) for x in catalog]
    positives, empty_rows = build_retrieval_training(splits["train"], helper_catalog)
    by_query = {}
    for x in positives:
        by_query.setdefault(x["query"], set()).add(x["canonical_id"])
    rows = []
    for x in positives:
        rows.append(
            {
                "query": x["query"],
                "qids": x["qids"],
                "positive_id": x["canonical_id"],
                "teacher_target": x["canonical_id"],
                "known_positive_ids": sorted(by_query[x["query"]]),
                "pair_id": hashlib.sha256((x["query"] + "\0" + x["canonical_id"]).encode()).hexdigest(),
            }
        )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "preparation.json").exists():
        raise FileExistsError("Prepared directory already exists; use a new output directory")
    write_json(out / "catalog.json", catalog)
    (out / "train_pairs.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    )
    write_json(
        out / "preparation.json",
        {
            "schema": "ports_agentselect_preparation_v1",
            "source_hashes": {str(p.resolve()): sha256_file(p) for p in paths},
            "split_checks": split_checks,
            "catalog_size": len(catalog),
            "train_rows": len(splits["train"]),
            "train_unique_queries": len(by_query),
            "train_positive_pairs": len(rows),
            "empty_bundle_rows": empty_rows,
            "teacher_target_policy": "canonical_tool_identifier_only; no invocation arguments exist in configuration targets",
            "hard_negative_policy": "exclude all known training positives for the query",
            "training_data_policy": "all normal training rows, deduplicated by query and positive tool; no subsampling",
            "output_hashes": {
                name: sha256_file(out / name) for name in ("catalog.json", "train_pairs.jsonl")
            },
        },
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "train", "validation", "test", "output_dir"):
        p.add_argument("--" + name.replace("_", "-"), required=True)
    a = p.parse_args()
    rows = prepare(a.catalog, a.train, a.validation, a.test, a.output_dir)
    print(json.dumps({"train_pairs": len(rows), "output_dir": a.output_dir}))
