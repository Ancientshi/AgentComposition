#!/usr/bin/env python3
"""Prepare controlled, observed ordinal comparisons for RouteLLM-adapted MF.

All compared agents must be present in the same original ranked list and have
identical non-backbone components. Unrated models are never sampled as losers.
Test targets are not read: frozen manifests supply query text and split IDs only.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.routellm.common import (
    backbone,
    control_fingerprint,
    file_sha256,
    normalize,
    query_id,
    split_queries,
    write_json,
    write_jsonl,
)
from baselines.routellm.source import load_part


POLICY = "Observed relative order among ranked positives with exactly matched non-backbone components; no unrated negatives or quality-gap claims"


def load_catalog(path):
    mapping = json.loads(Path(path).read_text())
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Model map must explicitly map raw model names to benchmark LLM tokens")
    if any(
        not isinstance(name, str)
        or not name
        or name != name.strip()
        or not isinstance(token, str)
        or re.fullmatch(r"<LLM_[^<>\r\n]+>", token) is None
        for name, token in mapping.items()
    ):
        raise ValueError("Invalid exact model-name or LLM-token mapping")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Different model versions must not be silently aliased to one benchmark token")
    return mapping, [
        {"model_id": index, "name": name, "output_token": mapping[name]}
        for index, name in enumerate(sorted(mapping))
    ]


def extract_part(
    root, part, model_field, model_ids, splits, max_ranked, ties, skip_uncatalogued, source_format
):
    rankings, agents, questions, source_hashes, _ = load_part(root, part, source_format)
    if not isinstance(rankings, dict):
        raise ValueError("Expected a rankings object keyed by original question ID")
    information = {
        aid: (backbone(agent, model_field), control_fingerprint(agent, model_field))
        for aid, agent in agents.items()
    }
    query_split = {key: split for split, rows in splits.items() for key in rows}
    observations, counts, uncatalogued = [], Counter(), set()
    for qid, original in rankings.items():
        if not isinstance(original, list) or any(not isinstance(aid, str) for aid in original):
            raise ValueError("Ordinal source rankings must be explicit ordered agent-ID lists")
        if len(original) != len(set(original)):
            raise ValueError("Source ranking repeats an agent ID")
        question = questions.get(qid, {})
        query = (
            normalize(question.get("input"))
            if isinstance(question, dict) and isinstance(question.get("input"), str)
            else ""
        )
        key = query_id(query) if query else ""
        split = query_split.get(key)
        if split not in {"train", "validation"}:
            counts[
                "excluded_test_questions" if split == "test" else "outside_frozen_train_validation"
            ] += 1
            continue
        counts[split + "_source_questions"] += 1
        ordered = original[:max_ranked]
        if any(aid not in information for aid in ordered):
            raise ValueError("A ranked source agent is missing from its catalog")
        tie_membership = {}
        positions = {aid: index for index, aid in enumerate(original)}
        for group_id, group in enumerate(ties.get(part, {}).get(qid, [])):
            if (
                not isinstance(group, list)
                or len(group) < 2
                or len(set(group)) != len(group)
                or any(aid not in positions or aid in tie_membership for aid in group)
            ):
                raise ValueError("Explicit tie groups must contain distinct, ranked agents exactly once")
            indices = sorted(positions[aid] for aid in group)
            if indices != list(range(indices[0], indices[-1] + 1)):
                raise ValueError("Explicit tied agents must occupy contiguous source-rank positions")
            tie_membership.update({aid: group_id for aid in group})
        controlled = defaultdict(list)
        seen = set()
        for rank, aid in enumerate(ordered, 1):
            name, controls = information[aid]
            if not name:
                counts["entries_without_verified_backbone"] += 1
                continue
            if name not in model_ids:
                uncatalogued.add(name)
                counts["uncatalogued_ranked_entries"] += 1
                if not skip_uncatalogued:
                    raise ValueError(
                        "A ranked backbone is outside the exact model map; review its schema and catalog coverage"
                    )
                continue
            model = model_ids[name]
            if (controls, model) in seen:
                counts["duplicate_same_model_same_controls"] += 1
                continue
            seen.add((controls, model))
            controlled[controls].append((rank, aid, model))
        for controls, entries in controlled.items():
            for earlier, later in itertools.combinations(entries, 2):
                rank_a, agent_a, model_a = earlier
                rank_b, agent_b, model_b = later
                is_tie = agent_a in tie_membership and tie_membership.get(agent_a) == tie_membership.get(
                    agent_b
                )
                first, second = sorted((model_a, model_b))
                target = 0.5 if is_tie else float(first == model_a)
                observations.append(
                    {
                        "query_id": key,
                        "split": split,
                        "model_a": first,
                        "model_b": second,
                        "target": target,
                        "source": {
                            "part": part,
                            "qid": qid,
                            "earlier_agent": agent_a,
                            "later_agent": agent_b,
                            "earlier_rank": rank_a,
                            "later_rank": rank_b,
                            "control_sha256": controls,
                            "explicit_tie": is_tie,
                        },
                    }
                )
                counts[split + "_observed_pairs"] += 1
    for source in source_hashes.values():
        if file_sha256(source["path"]) != source["sha256"]:
            raise ValueError("A raw source changed during preference preparation")
    return observations, {
        "files": source_hashes,
        "counts": dict(counts),
        "uncatalogued_names": sorted(uncatalogued),
    }


def merge_observations(observations):
    grouped = defaultdict(list)
    for row in observations:
        grouped[(row["split"], row["query_id"], row["model_a"], row["model_b"])].append(row)
    rows, conflicts = {"train": [], "validation": []}, 0
    for (split, key, first, second), values in sorted(grouped.items()):
        targets = {row["target"] for row in values}
        if len(targets) != 1:
            conflicts += 1
            continue
        rows[split].append(
            {
                "query_id": key,
                "model_a": first,
                "model_b": second,
                "target": next(iter(targets)),
                "label_kind": "observed_ordinal_configuration_preference",
                "sources": [row["source"] for row in values],
            }
        )
    return rows, conflicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prepared-data", type=Path, required=True)
    parser.add_argument(
        "--model-map",
        type=Path,
        required=True,
        help="Exact raw model name -> benchmark LLM token JSON object",
    )
    parser.add_argument(
        "--model-field",
        required=True,
        help="Verified scalar path; raw L.name and converted M.name are distinct schemas",
    )
    parser.add_argument("--source-format", choices=["legacy-json", "flat-jsonl"], required=True)
    parser.add_argument(
        "--verified-rank-semantics",
        type=Path,
        required=True,
        help="Evidence establishing within-query preference order; an ID list alone is insufficient",
    )
    parser.add_argument("--parts", nargs="+", default=["PartIII"])
    parser.add_argument("--max-ranked", type=int, default=10)
    parser.add_argument(
        "--ties", type=Path, help="Optional explicit part -> question ID -> list of tied agent-ID groups"
    )
    parser.add_argument("--skip-uncatalogued-models", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.max_ranked < 2:
        parser.error("At least two observed ranked agents are required")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Choose a fresh preparation output directory")
    splits, manifest_sources = split_queries(args.prepared_data)
    _, catalog = load_catalog(args.model_map)
    model_ids = {row["name"]: row["model_id"] for row in catalog}
    ties = json.loads(args.ties.read_text()) if args.ties else {}
    if not isinstance(ties, dict):
        raise ValueError("Tie metadata must be an explicit part/question mapping")
    observations, sources = [], {}
    for part in args.parts:
        values, report = extract_part(
            args.data_root,
            part,
            args.model_field,
            model_ids,
            splits,
            args.max_ranked,
            ties,
            args.skip_uncatalogued_models,
            args.source_format,
        )
        observations.extend(values)
        sources[part] = report
    preferences, conflicts = merge_observations(observations)
    queries = [
        {"query_id": key, "query": query, "split": split}
        for split, rows in splits.items()
        for key, query in rows.items()
    ]
    seen_models = {row[field] for row in preferences["train"] for field in ("model_a", "model_b")}
    report = {
        "schema_version": "routellm-controlled-ordinal-v1",
        "model_field": args.model_field,
        "source_format": args.source_format,
        "objective": "pairwise",
        "verified_rank_semantics_evidence": {
            "path": str(args.verified_rank_semantics.resolve()),
            "sha256": file_sha256(args.verified_rank_semantics),
        },
        "model_map_sha256": file_sha256(args.model_map),
        "manifest_sources": manifest_sources,
        "source_parts": sources,
        "preference_policy": POLICY,
        "max_ranked": args.max_ranked,
        "unrated_negative_sampling": False,
        "ties_sha256": file_sha256(args.ties) if args.ties else None,
        "ties_policy": "Retain only explicitly supplied ties at target0.5; never infer ties or gap magnitudes from adjacent ranks",
        "conflicting_query_model_pairs_dropped": conflicts,
        "counts": {
            "models": len(catalog),
            "queries": {split: len(rows) for split, rows in splits.items()},
            "preferences": {split: len(rows) for split, rows in preferences.items()},
            "training_models_covered": len(seen_models),
            "models_without_training_comparisons": [
                row["name"] for row in catalog if row["model_id"] not in seen_models
            ],
        },
        "code_sha256": {
            name: file_sha256(Path(__file__).parent / name)
            for name in ("prepare.py", "common.py", "source.py")
        },
        "label_limitations": "Source ordinal agent ranks are a supervised adaptation, not human response-quality comparisons, measured failures, costs or calibrated quality gaps.",
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{args.output_dir.name}.", dir=args.output_dir.parent))
    try:
        write_json(staging / "model_catalog.json", catalog)
        write_jsonl(staging / "queries.jsonl", queries)
        for split, rows in preferences.items():
            write_jsonl(staging / f"{split}_preferences.jsonl", rows)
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
