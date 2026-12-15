#!/usr/bin/env python3
"""Prepare query-only ToolGen bundle SFT while reusing the memorized vocabulary.

Every distinct training query and ordered successful tool bundle is one target.
Different successful bundles are separate examples, never merged into a union.
The backbone identifier is not supervised. Evaluation labels remain manifests.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.toolgen.prepare import (
    SPECIAL_TOOLS,
    canonical_tool,
    check_splits,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from training.critic.stage2.core import TOKEN, parse_target
from training.generator.compact_context import query_key

VERSION = "agentselect-toolgen-query-only-bundle-sft-v1"
EXPECTED_CATALOG = "8b52f9ed87c3080012d3306ef8043fe42d9bb3b279b88edba095dfc7b6c663ce"


def ordered_tools(target):
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Every training reference needs an explicit configuration target")
    text = target.split("<SPECIAL_END>", 1)[0].split("Explanation:", 1)[0]
    parsed = parse_target(text)
    result = list(
        dict.fromkeys(
            token
            for token in TOKEN.findall(text)
            if token not in SPECIAL_TOOLS and not token.startswith("<LLM_")
        )
    )
    if set(result) != set(parsed["tools"]):
        raise ValueError("Original-order tool parsing disagrees with the reference grammar")
    return result


def build_bundles(records, catalog, max_tools):
    by_id = {row["canonical_id"]: row for row in catalog}
    bundles = {}
    cardinalities = Counter()
    for line_number, row in enumerate(records, 1):
        tools = ordered_tools(row.get("target"))
        if not 1 <= len(tools) <= max_tools:
            raise ValueError(
                f"Training row {line_number} has {len(tools)} tools; "
                f"require 1..{max_tools}, never truncate or merge bundles"
            )
        canonical = tuple(canonical_tool(tool) for tool in tools)
        if len(canonical) != len(set(canonical)) or any(
            tool not in by_id or tool == "EMPTY" for tool in canonical
        ):
            raise ValueError(
                f"Training row {line_number} contains duplicate/nonfunctional/unknown resources"
            )
        query = query_key(row["query"])
        key = query, canonical
        if key not in bundles:
            atoms = [by_id[tool]["atomic_token"] for tool in canonical]
            bundles[key] = {
                "query": query,
                "qids": set(),
                "source_rows": [],
                "canonical_tool_order": list(canonical),
                "tool_order": tools,
                "atomic_tool_tokens": atoms,
                "messages": [
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": "".join(atoms)},
                ],
            }
        item = bundles[key]
        if row.get("qid") is not None:
            item["qids"].add(str(row["qid"]))
        item["source_rows"].append(line_number)
        cardinalities[len(tools)] += 1
    examples = []
    for value in bundles.values():
        value["qids"] = sorted(value["qids"])
        examples.append(value)
    if not examples:
        raise ValueError("No nonempty successful training bundles")
    return examples, {
        "source_training_rows": len(records),
        "bundle_training_rows": len(examples),
        "duplicate_query_ordered_bundle_rows": len(records) - len(examples),
        "source_tool_count_histogram": dict(sorted(cardinalities.items())),
        "bundle_tool_count_histogram": dict(
            sorted(Counter(len(x["atomic_tool_tokens"]) for x in examples).items())
        ),
        "unique_training_queries": len({row["query"] for row in examples}),
    }


def prepare(args):
    paths = {
        name: Path(getattr(args, name)).resolve()
        for name in ("catalog", "train_jsonl", "validation_jsonl", "test_manifest")
    }
    sources = {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in paths.items()}
    if sources["catalog"]["sha256"] != EXPECTED_CATALOG:
        raise ValueError("Require the unchanged vocabulary from the completed ToolGen memorization run")
    catalog = json.loads(paths["catalog"].read_text())
    if not isinstance(catalog, list) or not catalog:
        raise ValueError("Require the previous prepared catalog.json")
    if len({row["canonical_id"] for row in catalog}) != len(catalog) or len(
        {row["atomic_token"] for row in catalog}
    ) != len(catalog):
        raise ValueError("Catalog IDs and atomic tokens must be unique")
    splits = {
        "train": read_jsonl(paths["train_jsonl"]),
        "validation": read_jsonl(paths["validation_jsonl"]),
        "test": read_jsonl(paths["test_manifest"]),
    }
    split_checks = check_splits(splits)
    examples, counts = build_bundles(splits["train"], catalog, args.max_tools)
    for name, path in paths.items():
        if sha256_file(path) != sources[name]["sha256"]:
            raise ValueError(f"Source changed during preparation: {path}")
    destination = args.output_dir.resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("Choose a new empty output directory; earlier results stay separate")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        # Byte-copy the original catalog so its tokenizer/checkpoint hash remains exact.
        shutil.copy2(paths["catalog"], staging / "catalog.json")
        write_jsonl(staging / "bundle_train.jsonl", examples)
        for name, rows in splits.items():
            write_jsonl(staging / f"{name}_manifest.jsonl", rows)
        report = {
            "version": VERSION,
            "sources": sources,
            "counts": {
                **counts,
                "catalog_tools": len(catalog),
                "manifest_rows": {name: len(rows) for name, rows in splits.items()},
                "unique_queries": {
                    name: len({query_key(row["query"]) for row in rows}) for name, rows in splits.items()
                },
            },
            "split_checks": split_checks,
            "max_tools": args.max_tools,
            "training_policy": "One training query plus full ordered successful tool bundle; exact query/ordered-bundle duplicates only are merged",
            "query_policy": "Query text only; no retrieved descriptions, model identifiers, or historical bundles",
            "target_policy": "Contiguous original atomic tokens in original reference order, followed by upstream eot_id during tokenization",
            "multiple_references": "Separate targets, never the union of tools from alternative configurations",
            "vocabulary_reinitialized": False,
            "heldout_targets_used_for_training": False,
            "output_files": {
                path.name: {"sha256": sha256_file(path)} for path in sorted(staging.iterdir())
            },
        }
        write_json(staging / "preparation.json", report)
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-tools", type=int, default=6)
    args = parser.parse_args()
    if args.max_tools != 6:
        parser.error("This adaptation uses the existing six-tool domain")
    report = prepare(args)
    print(
        json.dumps(
            {"output_dir": str(args.output_dir.resolve()), "counts": report["counts"]},
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
