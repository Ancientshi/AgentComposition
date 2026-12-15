#!/usr/bin/env python3
"""Prepare catalog, distinct successful bundles and a train-only co-usage graph.

Validation/test labels are kept in separate manifests and never parsed here.
The co-usage observation unit is a distinct (normalized query, ordered bundle),
so duplicate backbone configurations cannot artificially increase edge weights.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from common import VERSION, fresh_directory, sha, write_json, write_rows
from baselines.toolgen.prepare import build_catalog, canonical_tool, check_splits, read_jsonl
from baselines.toolgen.bundle_prepare import ordered_tools
from training.generator.compact_context import query_key


def training_bundles(rows, catalog, max_tools=6):
    by_id = {entry["canonical_id"]: index for index, entry in enumerate(catalog)}
    distinct = {}
    skipped_empty = 0
    for number, row in enumerate(rows, 1):
        # Also accepts the prior query/bundle projection, without its atomic IDs.
        raw_tools = row.get("canonical_tool_order")
        if raw_tools is None:
            raw_tools = ordered_tools(row.get("target"))
        tools = [canonical_tool(value) for value in raw_tools]
        tools = [tool for tool in tools if tool and tool != "EMPTY"]
        if not tools:
            skipped_empty += 1
            continue
        if len(tools) != len(set(tools)) or not 1 <= len(tools) <= max_tools:
            raise ValueError(f"Training row {number}: require 1..{max_tools} distinct tools")
        if any(tool not in by_id for tool in tools):
            raise ValueError(f"Training row {number}: a target tool is absent from the catalog")
        query = query_key(row["query"])
        key = (query, tuple(tools))
        distinct.setdefault(
            key,
            {
                "query": query,
                "canonical_tool_order": tools,
                "tool_indices": [by_id[tool] for tool in tools],
                "source_rows": [],
            },
        )["source_rows"].append(number)
    if not distinct:
        raise ValueError("Training split contains no executable tool bundles")
    return list(distinct.values()), skipped_empty


def co_usage_graph(bundles, catalog_size):
    occurrences = Counter()
    pairs = Counter()
    for row in bundles:
        tools = row["tool_indices"]
        occurrences.update(tools)
        pairs.update(combinations(sorted(tools), 2))
    # Store each undirected edge once; the Laplacian loss doubles it to match
    # the paper's ordered u,v sum. Self-loops have zero loss and are omitted.
    edges = [
        [u, v, count / (occurrences[u] * occurrences[v]) ** 0.5, count]
        for (u, v), count in sorted(pairs.items())
    ]
    return {
        "catalog_size": catalog_size,
        "occurrences": [occurrences[i] for i in range(catalog_size)],
        "edges": edges,
        "edge_columns": ["u", "v", "cosine_co_usage", "co_occurrences"],
        "formula": "A_uv=C_uv/sqrt(C_uu*C_vv)",
        "self_loops_omitted": True,
        "observation_unit": "distinct normalized query and ordered successful training bundle",
        "validation_or_test_targets_used": False,
    }


def run(args):
    raw_catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    catalog = build_catalog(raw_catalog) if isinstance(raw_catalog, dict) else raw_catalog
    catalog = [row for row in catalog if row["canonical_id"] != "EMPTY"]
    required = {"canonical_id", "output_token", "documentation"}
    if not catalog or any(not required.issubset(row) for row in catalog):
        raise ValueError("Require original Tools/merge.json or a prepared executable catalog")
    if len({row["canonical_id"] for row in catalog}) != len(catalog):
        raise ValueError("Catalog identities must be unique")
    splits = {
        "train": read_jsonl(args.train_jsonl),
        "validation": read_jsonl(args.validation_jsonl),
        "test": read_jsonl(args.test_manifest),
    }
    checks = check_splits(splits)
    bundles, empty = training_bundles(splits["train"], catalog, args.max_tools)
    graph = co_usage_graph(bundles, len(catalog))
    fresh_directory(args.output_dir)
    write_json(args.output_dir / "catalog.json", catalog)
    write_rows(args.output_dir / "training_bundles.jsonl", bundles)
    write_json(args.output_dir / "co_usage_graph.json", graph)
    for split, rows in splits.items():
        write_rows(args.output_dir / f"{split}_manifest.jsonl", rows)
    sources = {
        name: {"path": str(path.resolve()), "sha256": sha(path)}
        for name, path in {
            "catalog": args.catalog,
            "train": args.train_jsonl,
            "validation": args.validation_jsonl,
            "test": args.test_manifest,
        }.items()
    }
    metadata = {
        "version": VERSION,
        "sources": sources,
        "split_checks": checks,
        "source_rows": {name: len(rows) for name, rows in splits.items()},
        "query_counts": {
            name: len({query_key(row["query"]) for row in rows}) for name, rows in splits.items()
        },
        "catalog_size": len(catalog),
        "training_bundle_count": len(bundles),
        "empty_training_rows_skipped": empty,
        "co_usage_edges": len(graph["edges"]),
        "max_tools": args.max_tools,
        "training_targets_from": "train only",
        "outputs": {
            name: sha(args.output_dir / name)
            for name in ["catalog.json", "training_bundles.jsonl", "co_usage_graph.json"]
        },
        "preparer_sha256": sha(Path(__file__)),
    }
    write_json(args.output_dir / "preparation.json", metadata)
    print(
        json.dumps(
            {
                "catalog_size": len(catalog),
                "training_bundles": len(bundles),
                "graph_edges": len(graph["edges"]),
                "queries": metadata["query_counts"],
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-tools", type=int, default=6)
    run(parser.parse_args())
