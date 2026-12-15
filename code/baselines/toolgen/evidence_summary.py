#!/usr/bin/env python3
"""Summarize the frozen ToolGen-versus-Ours comparison with paired uncertainty.

This script reads saved predictions only. Bootstrap samples resample matched
queries, with both methods evaluated against the same references on each draw.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from baselines.baseline1_run_component_retrieve_baseline import parse_cf_llm_candidates
from baselines.toolgen import evaluate


TABLE_METRICS = [
    "ToolR@1",
    "Tool-Hit@10",
    "CompR@1",
    "CR-Hit@1",
    "CR-Hit@10",
    "CR-MRR@10",
    "RDCR@10",
    "RDCP@10",
]


def index_queries(rows, name):
    indexed = {}
    for row in rows:
        key = evaluate.query_key(row)
        if key in indexed:
            raise ValueError(f"{name} contains duplicate normalized queries")
        indexed[key] = row
    return indexed


def reference_signatures(references):
    return {evaluate.core.signature(reference) for reference in references}


def cf_models(row):
    retrieval = row.get("retrieval", {})
    candidates = retrieval.get("parsed_cf_llm_candidates")
    if not candidates:
        candidates = parse_cf_llm_candidates(retrieval.get("cf_llm_response", {}), limit=10)
    tokens = [candidate["token"] for candidate in candidates[:10]]
    if not tokens or len(set(tokens)) != len(tokens):
        raise ValueError("CF source contains a missing or duplicate model ranking")
    return tokens


def percentile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def paired_bootstrap(differences, draws=10000, seed=42):
    generator = random.Random(seed)
    count = len(differences)
    sampled_means = []
    for _ in range(draws):
        total = sum(differences[generator.randrange(count)] for _ in range(count))
        sampled_means.append(100.0 * total / count)
    sampled_means.sort()
    return {
        "metric": "RDCR@10",
        "contrast": "ToolGen + CF minus Ours",
        "units": "percentage points",
        "mean_difference": 100.0 * sum(differences) / count,
        "ci_level": 0.95,
        "ci_low": percentile(sampled_means, 0.025),
        "ci_high": percentile(sampled_means, 0.975),
        "draws": draws,
        "seed": seed,
        "resampling_unit": "matched query",
        "scope": "Query-resampling uncertainty conditional on the saved predictions and fixed trained models.",
    }


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    temporary.replace(path)


def write_markdown(path, summary):
    lines = [
        "# ToolGen retrieval with CF pairing compared with Ours",
        "",
        f"Both methods were rescored on {summary['n']} matched queries with identical references.",
        f"The global tool count is {summary['tool_count']}.",
        "All table values use the 0–100 scale.",
        "",
        "| Method | " + " | ".join(TABLE_METRICS) + " |",
        "|---|" + "---:|" * len(TABLE_METRICS),
    ]
    for name, key in [("ToolGen + CF", "toolgen"), ("Ours", "ours")]:
        values = summary[key]["percent"]
        lines.append(
            "| " + name + " | " + " | ".join(f"{values[metric]:.2f}" for metric in TABLE_METRICS) + " |"
        )
    interval = summary["paired_rdcr"]
    counts = summary["paired_query_outcomes"]
    lines.extend(
        [
            "",
            f"The paired RDCR@10 difference (ToolGen + CF minus Ours) is {interval['mean_difference']:+.2f} percentage points, "
            f"with a 95% paired bootstrap interval of [{interval['ci_low']:+.2f}, {interval['ci_high']:+.2f}].",
            f"Across queries, ToolGen + CF wins {counts['toolgen_win']}, ties {counts['tie']}, and loses {counts['ours_win']}.",
            f"The bootstrap uses {interval['draws']:,} query-resampling draws with seed {interval['seed']}.",
            "",
            f"Failed queries count as zero. ToolGen + CF has {summary['toolgen_failure_count']} failed queries and "
            f"Ours has {summary['ours_failure_count']}.",
            "Missing ranks use zero contributions with the fixed ten-rank discount denominator.",
            "The interval conditions on these saved predictions and does not estimate variation from retraining or model sampling.",
            "",
            "Source hashes, reference agreement, CF-pairing checks, and the frozen selection are recorded in comparison.json.",
        ]
    )
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ours-results", type=Path, required=True)
    parser.add_argument("--cf-results", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    metadata_path = args.run_dir / "experiment_metadata.json"
    predictions_path = args.run_dir / "predictions.jsonl"
    metrics_path = args.run_dir / "metrics.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("split") != "test" or metadata.get("tool_only"):
        raise ValueError("Direct evidence requires a complete-configuration test run")
    predictions = evaluate.read_jsonl(predictions_path)
    recomputed, _ = evaluate.evaluate_run(metadata, predictions)
    if len(recomputed["tool_counts"]) != 1:
        raise ValueError("Test comparison requires one frozen validation-selected tool count")
    count = next(iter(recomputed["tool_counts"]))
    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if saved_metrics["protocol"] != metadata["protocol"]:
        raise ValueError("Saved metrics were computed under a different protocol")
    if saved_metrics.get("predictions_sha256") != evaluate.file_sha256(predictions_path):
        raise ValueError("Saved metrics do not describe the current predictions")
    for metric, value in recomputed["tool_counts"][count]["raw"].items():
        if abs(saved_metrics["tool_counts"][count]["raw"][metric] - value) > 1e-12:
            raise ValueError(f"Saved ToolGen metric differs on recomputation: {metric}")

    ours = index_queries(evaluate.read_jsonl(args.ours_results), "Ours")
    baseline = index_queries(predictions, "ToolGen")
    if set(ours) != set(baseline):
        raise ValueError("Ours and ToolGen must have exactly the same normalized query set")
    cf_path = args.cf_results or args.ours_results
    cf_cache = index_queries(evaluate.read_jsonl(cf_path), "CF source")
    if not set(baseline).issubset(cf_cache):
        raise ValueError("CF source does not cover every matched test query")
    if metadata.get("cf_results_sha256") != evaluate.file_sha256(cf_path):
        raise ValueError("Supplied CF source differs from the frozen inference source")

    selection = None
    if args.selection:
        if evaluate.file_sha256(args.selection) != metadata.get("selection_sha256"):
            raise ValueError("Selection source differs from the frozen test selection")
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        if selection["protocol"] != metadata["protocol"] or selection["tool_count"] != int(count):
            raise ValueError("Selection protocol or tool count differs from test inference")

    paired = []
    ours_metrics = []
    differences = []
    ours_failures = 0
    cf_pairing_count = 0
    for row in predictions:
        key = evaluate.query_key(row)
        other = ours[key]
        references = evaluate.references_for(row)
        if reference_signatures(references) != reference_signatures(evaluate.references_for(other)):
            raise ValueError(f"Ours and ToolGen have different references for case {row['case_id']}")
        baseline_results = row["by_tool_count"][count]["results"] if row["ok"] else []
        if row["ok"]:
            expected_models = cf_models(cf_cache[key])
            if [candidate["llm_token"] for candidate in baseline_results] != expected_models:
                raise ValueError(f"CF model order changed for case {row['case_id']}")
            expected_tools = set(row["by_tool_count"][count]["tool_tokens"])
            if any(set(candidate["tool_tokens"]) != expected_tools for candidate in baseline_results):
                raise ValueError(
                    f"CF-paired configurations use inconsistent tools for case {row['case_id']}"
                )
            cf_pairing_count += 1
        other_ok = other.get("ok", True)
        ours_failures += int(not other_ok)
        baseline_scores = evaluate.score_results(baseline_results, references)
        other_scores = evaluate.score_results(other.get("results", []) if other_ok else [], references)
        ours_metrics.append(other_scores)
        delta = baseline_scores["RDCR@10"] - other_scores["RDCR@10"]
        differences.append(delta)
        paired.append(
            {
                "case_id": row["case_id"],
                "query_sha256": hashlib.sha256(key.encode("utf-8")).hexdigest(),
                "toolgen_rdcr": baseline_scores["RDCR@10"],
                "ours_rdcr": other_scores["RDCR@10"],
                "difference_percentage_points": 100.0 * delta,
            }
        )
    ours_aggregate = evaluate.aggregate(ours_metrics)
    summary = {
        "n": len(predictions),
        "tool_count": int(count),
        "protocol": metadata["protocol"],
        "selection": selection,
        "toolgen": recomputed["tool_counts"][count],
        "ours": ours_aggregate,
        "toolgen_failure_count": recomputed["failure_count"],
        "ours_failure_count": ours_failures,
        "paired_rdcr": paired_bootstrap(differences),
        "paired_query_outcomes": {
            "toolgen_win": sum(value > 1e-12 for value in differences),
            "tie": sum(abs(value) <= 1e-12 for value in differences),
            "ours_win": sum(value < -1e-12 for value in differences),
        },
        "audit": {
            "query_sets_equal": True,
            "reference_sets_equal": True,
            "reference_agreement_count": len(predictions),
            "cf_pairing_checked_successful_cases": cf_pairing_count,
            "all_cases_in_denominator": True,
            "discount_denominator_ranks": 10,
            "reference_policy": "Each complete reference is scored separately and the metric takes its best reference.",
        },
        "sources": {
            "experiment_metadata": {
                "path": str(metadata_path.resolve()),
                "sha256": evaluate.file_sha256(metadata_path),
            },
            "predictions": {
                "path": str(predictions_path.resolve()),
                "sha256": evaluate.file_sha256(predictions_path),
            },
            "ours": {
                "path": str(args.ours_results.resolve()),
                "sha256": evaluate.file_sha256(args.ours_results),
            },
            "cf_cache": {"path": str(cf_path.resolve()), "sha256": evaluate.file_sha256(cf_path)},
            "evaluator_sha256": evaluate.file_sha256(Path(evaluate.__file__)),
            "evidence_summary_sha256": evaluate.file_sha256(Path(__file__)),
        },
    }
    output = args.output_dir or args.run_dir
    output.mkdir(parents=True, exist_ok=True)
    evaluate.write_json(output / "comparison.json", summary)
    write_jsonl(output / "paired_rdcr.jsonl", paired)
    write_markdown(output / "comparison.md", summary)
    print(
        json.dumps(
            {
                "n": summary["n"],
                "tool_count": summary["tool_count"],
                "paired_rdcr": summary["paired_rdcr"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
