#!/usr/bin/env python3
"""Prepare a catalog-only atomic vocabulary and split-safe ToolGen retrieval data.

Inputs are a Tools/merge.json name-to-metadata object and three JSONL files.
Each JSONL row contains query and optionally qid. Training rows additionally
require target in the existing <LLM_...> <TOOL_SEP> ... <SPECIAL_END> grammar.

Outputs
  catalog.json contains a list of canonical_id, output_token, atomic_token,
  init_text, documentation, original_names, and metadata_by_original_name.
  memorization.jsonl and retrieval_train.jsonl contain messages with one user
  turn and one assistant turn whose entire content is one atomic tool token.
  retrieval_train.jsonl also records query, qids, and canonical_id.
  train_manifest.jsonl, validation_manifest.jsonl, and test_manifest.jsonl
  preserve original input records, including evaluation labels, separately.
  preparation.json records source/output hashes, counts, and split checks.

The vocabulary depends only on the supplied catalog. Retrieval positives come
only from training targets and are deduplicated by normalized query and tool.
No validation/test target is parsed to build the vocabulary or training data.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.reference.exp3.evaluate_ranked_recall_baseline1 import clean_tool_token
from training.critic.stage2.core import parse_target
from training.generator.compact_context import query_key


SPECIAL_TOOLS = {"<TOOL_SEP>", "<TOOL_EMPTY>", "<SPECIAL_END>", "<UNK_TOOL>"}
REVERSIBLE_TOOL = re.compile(r"[^<>\r\n]+&&[^<>\r\n]+\Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("query"), str):
                raise ValueError(f"{path}:{line_number} must contain an object with a query string")
            if not query_key(row["query"]):
                raise ValueError(f"{path}:{line_number} contains an empty query")
            records.append(row)
    if not records:
        raise ValueError(f"No records in {path}")
    return records


def canonical_tool(name: str) -> str:
    name = name.strip()
    if name in SPECIAL_TOOLS:
        return ""
    name = clean_tool_token(name)
    if name.startswith("<<") and name.endswith(">>"):
        name = name[2:-2]
    elif name.startswith("<TOOL_") and name.endswith(">"):
        name = name[len("<TOOL_") : -1]
    # Internal whitespace is part of an identifier in the benchmark evaluator.
    return name.strip()


def metadata_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return "\n".join(f"{key}: {metadata_text(value[key])}" for key in sorted(value))
    if isinstance(value, list):
        return "\n".join(metadata_text(item) for item in value)
    return str(value).strip()


def build_catalog(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Catalog must be a nonempty Tools/merge.json name-to-metadata object")
    grouped: dict[str, dict[str, Any]] = {}
    for original_name, metadata in sorted(raw.items()):
        canonical_id = canonical_tool(original_name)
        if not canonical_id:
            continue
        grouped.setdefault(canonical_id, {})[original_name] = metadata
    if not grouped:
        raise ValueError("Catalog has no usable tool identifiers")

    reusable_tokens = {
        canonical_id: f"<<{canonical_id}>>"
        for canonical_id in grouped
        if canonical_id.count("&&") == 1 and REVERSIBLE_TOOL.fullmatch(canonical_id)
    }
    used_tokens = set(reusable_tokens.values())
    entries = []
    for canonical_id, metadata_by_name in sorted(grouped.items()):
        atomic_token = reusable_tokens.get(canonical_id)
        if atomic_token is None:
            digest = hashlib.sha256(canonical_id.encode("utf-8")).hexdigest()
            atomic_token = f"<<AgentSelect&&T{digest[:16]}>>"
            counter = 0
            while atomic_token in used_tokens:
                counter += 1
                suffix = hashlib.sha256(f"{canonical_id}\0{counter}".encode("utf-8")).hexdigest()
                atomic_token = f"<<AgentSelect&&T{suffix}>>"
        used_tokens.add(atomic_token)
        original_names = sorted(metadata_by_name)
        documentation_parts = [f"Tool identifier: {canonical_id}"]
        for name, metadata in metadata_by_name.items():
            documentation_parts.append(f"Original name: {name}")
            text = metadata_text(metadata)
            if text:
                documentation_parts.append(text)
        output_tokens = {clean_tool_token(name) for name in original_names}
        if len(output_tokens) != 1:
            raise ValueError(
                f"Catalog aliases have ambiguous benchmark output tokens for {canonical_id!r}"
            )
        output_token = output_tokens.pop()
        entries.append(
            {
                "canonical_id": canonical_id,
                "output_token": output_token,
                "atomic_token": atomic_token,
                "init_text": " ".join(canonical_id.replace("&&", " ").replace("_", " ").split()),
                "documentation": "\n".join(documentation_parts),
                "original_names": original_names,
                "metadata_by_original_name": metadata_by_name,
            }
        )
    return entries


def split_identities(records: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    queries = set()
    qids = set()
    for record in records:
        queries.add(query_key(record["query"]))
        if isinstance(record.get("original_query"), str) and query_key(record["original_query"]):
            queries.add(query_key(record["original_query"]))
        for source in (record, record.get("source_example", {})):
            if isinstance(source, dict) and source.get("qid") is not None:
                qid = str(source["qid"]).strip()
                if qid:
                    qids.add(qid)
    return queries, qids


def check_splits(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    identities = {name: split_identities(records) for name, records in splits.items()}
    checks = {}
    for first, second in itertools.combinations(splits, 2):
        shared_queries = identities[first][0] & identities[second][0]
        shared_qids = identities[first][1] & identities[second][1]
        if shared_queries or shared_qids:
            raise ValueError(
                f"Split overlap between {first} and {second}: "
                f"{len(shared_queries)} normalized queries, {len(shared_qids)} qids"
            )
        checks[f"{first}_vs_{second}"] = {"query_overlap": 0, "qid_overlap": 0}
    return checks


def messages(user_text: str, atomic_token: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": atomic_token},
    ]


def build_retrieval_training(
    records: list[dict[str, Any]], catalog: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int]:
    by_id = {entry["canonical_id"]: entry for entry in catalog}
    positive_qids: dict[tuple[str, str], set[str]] = {}
    empty_bundle_rows = 0
    for line_number, record in enumerate(records, 1):
        target = record.get("target")
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"Training record {line_number} has no target string")
        configuration = target.split("<SPECIAL_END>", 1)[0].split("Explanation:", 1)[0]
        reference = parse_target(configuration)
        if not reference["tools"]:
            empty_bundle_rows += 1
        query = query_key(record["query"])
        for tool in reference["tools"]:
            canonical_id = canonical_tool(tool)
            if canonical_id not in by_id:
                raise ValueError(
                    f"Training record {line_number} refers to a tool absent from the catalog: {tool!r}"
                )
            qids = positive_qids.setdefault((query, canonical_id), set())
            if record.get("qid") is not None:
                qids.add(str(record["qid"]))
    positives = []
    for (query, canonical_id), qids in sorted(positive_qids.items()):
        atomic_token = by_id[canonical_id]["atomic_token"]
        positives.append(
            {
                "query": query,
                "qids": sorted(qids),
                "canonical_id": canonical_id,
                "atomic_token": atomic_token,
                "messages": messages(query, atomic_token),
            }
        )
    if not positives:
        raise ValueError("Training data contains no tool retrieval positives")
    return positives, empty_bundle_rows


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    source_paths = {
        "catalog": args.catalog.resolve(),
        "train_jsonl": args.train_jsonl.resolve(),
        "validation_jsonl": args.validation_jsonl.resolve(),
        "test_manifest": args.test_manifest.resolve(),
    }
    sources = {
        name: {"path": str(path), "sha256": sha256_file(path)} for name, path in source_paths.items()
    }
    raw_catalog = json.loads(source_paths["catalog"].read_text(encoding="utf-8"))
    catalog = build_catalog(raw_catalog)
    splits = {
        "train": read_jsonl(source_paths["train_jsonl"]),
        "validation": read_jsonl(source_paths["validation_jsonl"]),
        "test": read_jsonl(source_paths["test_manifest"]),
    }
    split_checks = check_splits(splits)
    positives, empty_bundle_rows = build_retrieval_training(splits["train"], catalog)
    memorization = [
        {
            "canonical_id": entry["canonical_id"],
            "atomic_token": entry["atomic_token"],
            "messages": messages(
                "Find the tool described below.\n\n" + entry["documentation"], entry["atomic_token"]
            ),
        }
        for entry in catalog
    ]
    for name, path in source_paths.items():
        if sha256_file(path) != sources[name]["sha256"]:
            raise ValueError(f"Input changed during preparation: {path}")

    output_dir = args.output_dir.resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"Output must be absent or an empty directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    try:
        write_json(staging / "catalog.json", catalog)
        write_jsonl(staging / "memorization.jsonl", memorization)
        write_jsonl(staging / "retrieval_train.jsonl", positives)
        for name, rows in splits.items():
            write_jsonl(staging / f"{name}_manifest.jsonl", rows)
        report = {
            "version": "agentselect-toolgen-retrieval-v1",
            "sources": sources,
            "counts": {
                "catalog_source_entries": len(raw_catalog),
                "catalog_tools": len(catalog),
                "memorization_rows": len(memorization),
                "retrieval_training_rows": len(positives),
                "training_empty_bundle_rows": empty_bundle_rows,
                "manifest_rows": {name: len(rows) for name, rows in splits.items()},
                "unique_queries": {
                    name: len({query_key(row["query"]) for row in rows}) for name, rows in splits.items()
                },
            },
            "split_checks": split_checks,
            "catalog_policy": "Supplied catalog only; held-out labels are preserved only in evaluation manifests",
            "training_policy": "One atomic token per training query-tool positive; normalized query-tool deduplication",
            "output_files": {
                path.name: {"sha256": sha256_file(path)} for path in sorted(staging.iterdir())
            },
        }
        write_json(staging / "preparation.json", report)
        os.replace(staging, output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args)
    print(
        json.dumps(
            {"output_dir": str(args.output_dir.resolve()), "counts": report["counts"]},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
