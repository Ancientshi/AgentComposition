#!/usr/bin/env python3
"""Extract positive backbone identities from the original frozen SFT records.

Only train/validation reference model IDs provide supervision. Tools, contexts,
within-query order and test target fields do not enter this adapter's labels.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.routellm.common import (
    file_sha256,
    query_id,
    read_jsonl,
    split_queries,
    write_json,
    write_jsonl,
)
from baselines.routellm.prepare import load_catalog
from training.critic.stage2.core import parse_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared-data",
        type=Path,
        required=True,
        help="Original train/validation/test manifest directory",
    )
    parser.add_argument(
        "--model-map",
        type=Path,
        required=True,
        help="Exact catalog model name -> existing benchmark token",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Choose a fresh preparation directory")
    model_map_hash = file_sha256(args.model_map)
    _, catalog = load_catalog(args.model_map)
    by_token = {row["output_token"]: row["model_id"] for row in catalog}
    splits, sources = split_queries(args.prepared_data)
    examples, source_rows = {}, {}
    for split in ("train", "validation"):
        positives, lineage = defaultdict(set), defaultdict(list)
        rows = read_jsonl(args.prepared_data / f"{split}_manifest.jsonl")
        source_rows[split] = len(rows)
        for line, row in enumerate(rows, 1):
            key = query_id(row["query"])
            if key not in splits[split] or not isinstance(row.get("target"), str):
                raise ValueError("Source supervision does not match its frozen query split")
            model_token = parse_target(row["target"])["llm"]
            if model_token not in by_token:
                raise ValueError(
                    "An observed training/validation model is absent from the exact catalog; no test-based vocabulary repair is permitted"
                )
            model = by_token[model_token]
            positives[key].add(model)
            lineage[key].append(
                {"split": split, "source_line": line, "qid": row.get("qid"), "positive_model_id": model}
            )
        examples[split] = [
            {
                "query_id": key,
                "positive_model_ids": sorted(values),
                "label_kind": "recorded_positive_backbone_id",
                "sources": lineage[key],
            }
            for key, values in sorted(positives.items())
        ]
    queries = [
        {"query_id": key, "query": query, "split": split}
        for split, values in splits.items()
        for key, query in values.items()
    ]
    observed = {model for row in examples["train"] for model in row["positive_model_ids"]}
    report = {
        "schema_version": "routellm-recorded-sft-positive-v1",
        "method": "RouteLLM-MF (adapted)",
        "objective": "multi_positive_ce",
        "manifest_sources": sources,
        "model_map_sha256": model_map_hash,
        "positive_policy": "Uniform supervision over recorded train/validation positive backbone identities for each exact normalized query; no within-positive preference order",
        "model_vocabulary_policy": "External benchmark catalog fixed independently of evaluation targets; exact existing token spellings only",
        "unrated_negative_sampling": False,
        "pairwise_preference_labels": False,
        "test_targets_used_for_supervision": False,
        "retrieved_models_used_as_reference_labels": False,
        "counts": {
            "models": len(catalog),
            "source_rows": source_rows,
            "queries": {split: len(values) for split, values in splits.items()},
            "supervised_queries": {split: len(values) for split, values in examples.items()},
            "training_positive_models": len(observed),
            "models_without_observed_training_positives": [
                row["name"] for row in catalog if row["model_id"] not in observed
            ],
        },
        "limitations": "Recorded configuration backbones are positive recommendation labels, not pairwise response-quality judgments or empirical failures of other models.",
        "code_sha256": {
            name: file_sha256(Path(__file__).parent / name)
            for name in ("prepare_sft_positive.py", "prepare.py", "common.py")
        },
    }
    for source in sources.values():
        if file_sha256(source["path"]) != source["sha256"]:
            raise ValueError("A frozen source manifest changed during preparation")
    if file_sha256(args.model_map) != model_map_hash:
        raise ValueError("The model catalog changed during preparation")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{args.output_dir.name}.", dir=args.output_dir.parent))
    try:
        write_json(staging / "model_catalog.json", catalog)
        write_jsonl(staging / "queries.jsonl", queries)
        for split, rows in examples.items():
            write_jsonl(staging / f"{split}_positives.jsonl", rows)
        report["outputs_sha256"] = {path.name: file_sha256(path) for path in staging.iterdir()}
        write_json(staging / "preparation.json", report)
        if args.output_dir.exists():
            args.output_dir.rmdir()
        staging.replace(args.output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
