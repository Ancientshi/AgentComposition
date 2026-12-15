#!/usr/bin/env python3
"""Prepare observed positive model sets with the benchmark's explicit top-k policy.

Order within each declared positive prefix is ignored. Unrated models are never
assigned measured failure or pairwise-loss labels. Frozen manifests supply only
query text/split membership; no test reference target is read.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.routellm.common import (
    backbone,
    file_sha256,
    normalize,
    query_id,
    split_queries,
    write_json,
    write_jsonl,
)
from baselines.routellm.prepare import load_catalog
from baselines.routellm.source import load_part


def collect_positives(
    root, parts, source_format, model_field, model_ids, splits, positive_topk, skip_uncatalogued
):
    query_split = {key: split for split, queries in splits.items() for key in queries}
    groups = {"train": defaultdict(set), "validation": defaultdict(set)}
    lineage = {"train": defaultdict(list), "validation": defaultdict(list)}
    reports = {}
    for part in parts:
        rankings, agents, questions, sources, _ = load_part(root, part, source_format)
        names = {aid: backbone(agent, model_field) for aid, agent in agents.items()}
        counts, missing_models = Counter(), set()
        for qid, ranked in rankings.items():
            if (
                not isinstance(ranked, list)
                or any(not isinstance(aid, str) for aid in ranked)
                or len(ranked) != len(set(ranked))
            ):
                raise ValueError("Expected distinct, explicitly listed source agent IDs")
            question = questions.get(qid, {})
            query = (
                normalize(question.get("input"))
                if isinstance(question, dict) and isinstance(question.get("input"), str)
                else ""
            )
            key = query_id(query) if query else ""
            split = query_split.get(key)
            if split not in groups:
                counts[
                    "excluded_test_questions" if split == "test" else "outside_frozen_train_validation"
                ] += 1
                continue
            positive_agents = ranked[: positive_topk[part]]
            if any(aid not in names for aid in positive_agents):
                raise ValueError("A declared positive agent is absent from its catalog")
            positives = set()
            used_agents = []
            for aid in positive_agents:
                name = names[aid]
                if not name:
                    counts["positive_entries_without_verified_backbone"] += 1
                    continue
                if name not in model_ids:
                    missing_models.add(name)
                    counts["uncatalogued_positive_entries"] += 1
                    if not skip_uncatalogued:
                        raise ValueError(
                            "A positive backbone is outside the exact model map; review mapping and source version"
                        )
                    continue
                positives.add(model_ids[name])
                used_agents.append(aid)
            counts[split + "_matched_source_questions"] += 1
            if not positives:
                counts[split + "_questions_without_catalogued_positive"] += 1
                continue
            groups[split][key].update(positives)
            lineage[split][key].append(
                {
                    "part": part,
                    "qid": qid,
                    "positive_prefix_length": positive_topk[part],
                    "observed_positive_agents": used_agents,
                    "observed_positive_model_ids": sorted(positives),
                }
            )
        for source in sources.values():
            if file_sha256(source["path"]) != source["sha256"]:
                raise ValueError("A source changed during positive-set preparation")
        reports[part] = {
            "files": sources,
            "counts": dict(counts),
            "uncatalogued_names": sorted(missing_models),
        }
    result = {
        split: [
            {
                "query_id": key,
                "positive_model_ids": sorted(values),
                "label_kind": "observed_positive_model_set",
                "sources": lineage[split][key],
            }
            for key, values in sorted(queries.items())
        ]
        for split, queries in groups.items()
    }
    return result, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prepared-data", type=Path, required=True)
    parser.add_argument("--source-format", choices=["legacy-json", "flat-jsonl"], required=True)
    parser.add_argument("--model-field", required=True)
    parser.add_argument("--model-map", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", default=["PartI"])
    parser.add_argument(
        "--positive-topk",
        default="PartI=10,PartIII=5",
        help="Predeclared benchmark-positive prefix length by part",
    )
    parser.add_argument(
        "--positive-policy-evidence",
        type=Path,
        required=True,
        help="Source documenting the reused positive top-k interpretation",
    )
    parser.add_argument("--skip-uncatalogued-models", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    policies = {}
    for item in args.positive_topk.split(","):
        name, value = item.split("=", 1)
        if name in policies or int(value) < 1:
            raise ValueError("Positive prefixes must be unique positive integers")
        policies[name] = int(value)
    if any(part not in policies for part in args.parts):
        raise ValueError("Every source part needs an explicit positive-prefix policy")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Choose a fresh preparation directory")
    policy_hash = file_sha256(args.positive_policy_evidence)
    model_map_hash = file_sha256(args.model_map)
    splits, manifest_sources = split_queries(args.prepared_data)
    _, catalog = load_catalog(args.model_map)
    model_ids = {row["name"]: row["model_id"] for row in catalog}
    positive_rows, sources = collect_positives(
        args.data_root,
        args.parts,
        args.source_format,
        args.model_field,
        model_ids,
        splits,
        policies,
        args.skip_uncatalogued_models,
    )
    queries = [
        {"query_id": key, "query": query, "split": split}
        for split, values in splits.items()
        for key, query in values.items()
    ]
    train_seen = {model for row in positive_rows["train"] for model in row["positive_model_ids"]}
    report = {
        "schema_version": "routellm-positive-model-set-v1",
        "objective": "multi_positive_ce",
        "method": "RouteLLM-MF (adapted)",
        "source_format": args.source_format,
        "model_field": args.model_field,
        "positive_policy": "Uniform supervision over observed benchmark-positive model identities; no within-positive order or win/loss gap is imposed",
        "positive_topk_by_part": {part: policies[part] for part in args.parts},
        "positive_policy_evidence": {
            "path": str(args.positive_policy_evidence.resolve()),
            "sha256": policy_hash,
        },
        "model_map_sha256": model_map_hash,
        "manifest_sources": manifest_sources,
        "source_parts": sources,
        "unrated_negative_sampling": False,
        "pairwise_preference_labels": False,
        "test_targets_read": False,
        "same_text_source_policy": "Union observed positive identities for the exact same frozen normalized query; never concatenate source ranks or create a global ranking",
        "counts": {
            "models": len(catalog),
            "queries": {split: len(values) for split, values in splits.items()},
            "supervised_queries": {split: len(values) for split, values in positive_rows.items()},
            "training_positive_models": len(train_seen),
            "models_without_observed_training_positives": [
                row["name"] for row in catalog if row["model_id"] not in train_seen
            ],
        },
        "limitations": "Models outside an observed positive set are unobserved softmax alternatives, not empirical failures. Projected configuration positives are recommendation labels, not measured backbone utility under the fixed test tool set.",
        "code_sha256": {
            name: file_sha256(Path(__file__).parent / name)
            for name in ("prepare_positive.py", "prepare.py", "source.py", "common.py")
        },
    }
    if (
        file_sha256(args.model_map) != model_map_hash
        or file_sha256(args.positive_policy_evidence) != policy_hash
    ):
        raise ValueError("The model map or positive-policy evidence changed during preparation")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{args.output_dir.name}.", dir=args.output_dir.parent))
    try:
        write_json(staging / "model_catalog.json", catalog)
        write_jsonl(staging / "queries.jsonl", queries)
        for split, rows in positive_rows.items():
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
