#!/usr/bin/env python3
"""Evaluate ToolGen + CF configuration outputs and select tool count on validation.

All prediction rows contribute to the query-macro denominator. Failed rows and
missing result ranks contribute zero. Configuration selection uses RDCR@10,
then RDCP@10, then the smaller global tool count. Query-only validation uses
tool F1 with a smaller-count tie break. Test runs cannot write a selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from training.critic.stage2 import core


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def query_key(row):
    example = row.get("dataset_example", {})
    query = row.get("query") or example.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Each row must contain a nonempty query")
    return core.norm(query)


def references_for(row):
    targets = row.get("references")
    if targets is None:
        target = row.get("dataset_example", {}).get("target")
        targets = [target]
    if not isinstance(targets, list) or not targets:
        raise ValueError("Each query requires a nonempty reference list")
    references = []
    seen = set()
    for target in targets:
        if not isinstance(target, str):
            raise ValueError("Reference targets must be serialized configuration strings")
        reference = core.parse_target(target)
        signature = core.signature(reference)
        if signature not in seen:
            references.append(reference)
            seen.add(signature)
    return references


def candidates_for(results):
    if not isinstance(results, list):
        raise ValueError("Ranked results must be a list")
    candidates = []
    for index, result in enumerate(results[:10], 1):
        if not isinstance(result, dict):
            raise ValueError("Each ranked result must be an object")
        if result.get("rank", index) != index:
            raise ValueError("Stored ranks must agree with explicit result order")
        llm = result.get("llm_token", result.get("llm", ""))
        tools = result.get("tool_tokens", result.get("tools", []))
        if not isinstance(llm, str) or not isinstance(tools, list):
            raise ValueError("Invalid model or tool fields in a configuration")
        if any(not isinstance(tool, str) for tool in tools):
            raise ValueError("Tool identifiers must be strings")
        candidates.append(
            {
                "llm": llm,
                "tools": sorted(set(tools) - {"<TOOL_EMPTY>"}),
            }
        )
    return candidates


def score_results(results, references):
    candidates = candidates_for(results)
    scores = [float(len(candidates) - index) for index in range(len(candidates))]
    metrics = core.ranked_metrics(candidates, scores, references)
    metrics["CR-Hit@1"] = core.metrics(candidates[0], references)["agent_hit"] if candidates else 0.0
    if any(not math.isfinite(value) for value in metrics.values()):
        raise ValueError("Nonfinite evaluation metric")
    return metrics


def score_tool_tokens(tool_tokens, references):
    if not isinstance(tool_tokens, list) or any(not isinstance(token, str) for token in tool_tokens):
        raise ValueError("Tool-only predictions require a list of tool identifiers")
    predicted = set(tool_tokens) - {"<TOOL_EMPTY>"}
    per_reference = []
    for reference in references:
        expected = set(reference["tools"])
        overlap = len(predicted & expected)
        precision = overlap / len(predicted) if predicted else float(not expected)
        recall = overlap / len(expected) if expected else 1.0
        total = len(predicted) + len(expected)
        f1 = 2.0 * overlap / total if total else 1.0
        per_reference.append({"ToolP@1": precision, "ToolR@1": recall, "ToolF1@1": f1})
    return {key: max(metrics[key] for metrics in per_reference) for key in per_reference[0]}


def aggregate(rows):
    if not rows:
        raise ValueError("Cannot evaluate an empty query set")
    keys = rows[0].keys()
    raw = {key: sum(row[key] for row in rows) / len(rows) for key in keys}
    return {"n": len(rows), "raw": raw, "percent": {key: 100.0 * value for key, value in raw.items()}}


def validate_predictions(metadata, predictions):
    if metadata.get("split") not in {"validation", "test"}:
        raise ValueError("Experiment split must be validation or test")
    if not isinstance(metadata.get("protocol"), dict):
        raise ValueError("Experiment metadata must contain a protocol object")
    if not isinstance(metadata.get("tool_only", False), bool):
        raise ValueError("tool_only must be a boolean")
    if metadata.get("tool_only") and metadata["split"] != "validation":
        raise ValueError("Tool-only evaluation is supported only for validation")
    if not predictions:
        raise ValueError("Prediction file is empty")
    ids = [row.get("case_id") for row in predictions]
    if any(not isinstance(case_id, str) or not case_id for case_id in ids):
        raise ValueError("Each prediction requires a nonempty case_id")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate prediction case IDs")
    if len({query_key(row) for row in predictions}) != len(predictions):
        raise ValueError("Expected one prediction per normalized query")
    expected_ids = metadata.get("expected_case_ids")
    if expected_ids is not None:
        if ids != expected_ids:
            raise ValueError("Predictions differ from the complete ordered case manifest")
    elif metadata.get("num_cases") != len(predictions):
        raise ValueError("Metadata must identify the full expected query count")
    tool_counts = metadata.get("tool_counts")
    if tool_counts is None:
        successful = next((row for row in predictions if row.get("ok") is True), None)
        if successful is None:
            raise ValueError("All queries failed and tool_counts are absent from metadata")
        tool_counts = [int(value) for value in successful["by_tool_count"]]
    counts = sorted(set(int(value) for value in tool_counts))
    if not counts or counts[0] < 1:
        raise ValueError("Tool counts must be positive integers")
    expected_keys = {str(count) for count in counts}
    for row in predictions:
        if row.get("ok") is True and set(row.get("by_tool_count", {})) != expected_keys:
            raise ValueError(f"Inconsistent tool-count outputs for {row['case_id']}")
        if row.get("ok") not in {True, False}:
            raise ValueError("Every prediction must explicitly declare ok")
    return counts


def evaluate_run(metadata, predictions):
    counts = validate_predictions(metadata, predictions)
    tool_only = metadata.get("tool_only", False)
    metrics_by_count = {count: [] for count in counts}
    per_query = []
    failures = []
    for row in predictions:
        references = references_for(row)
        entry = {"case_id": row["case_id"], "query": row["query"], "by_tool_count": {}}
        if row["ok"] is False:
            failures.append({"case_id": row["case_id"], "error": row.get("error")})
        for count in counts:
            if tool_only:
                if row["ok"]:
                    metrics = score_tool_tokens(
                        row["by_tool_count"][str(count)]["tool_tokens"], references
                    )
                else:
                    metrics = {"ToolP@1": 0.0, "ToolR@1": 0.0, "ToolF1@1": 0.0}
            else:
                results = row["by_tool_count"][str(count)]["results"] if row["ok"] else []
                metrics = score_results(results, references)
            metrics_by_count[count].append(metrics)
            entry["by_tool_count"][str(count)] = metrics
        per_query.append(entry)
    summary = {
        "split": metadata["split"],
        "tool_only": tool_only,
        "protocol": metadata["protocol"],
        "n": len(predictions),
        "failures": failures,
        "failure_count": len(failures),
        "tool_counts": {str(count): aggregate(metrics_by_count[count]) for count in counts},
        "metric_implementation": str(PROJECT_ROOT / "training/critic/stage2/core.py"),
        "metric_implementation_sha256": file_sha256(PROJECT_ROOT / "training/critic/stage2/core.py"),
        "evaluator_sha256": file_sha256(Path(__file__)),
    }
    return summary, per_query


def compare_ours(path, predictions, summary):
    ours_rows = read_jsonl(path)
    ours = {}
    for row in ours_rows:
        key = query_key(row)
        if key in ours:
            raise ValueError("Ours contains duplicate normalized queries")
        ours[key] = row
    expected_keys = {query_key(row) for row in predictions}
    if set(ours) != expected_keys:
        raise ValueError("Ours and ToolGen must have exactly the same normalized query set")
    scored = []
    failures = 0
    for row in predictions:
        other = ours[query_key(row)]
        if other.get("ok", True) is False:
            failures += 1
            results = []
        else:
            results = other.get("results", [])
        scored.append(score_results(results, references_for(row)))
    aggregate_ours = aggregate(scored)
    return {
        "source": str(Path(path).resolve()),
        "source_sha256": file_sha256(path),
        "failure_count": failures,
        **aggregate_ours,
        "toolgen_minus_ours_percent": {
            count: {
                key: value - aggregate_ours["percent"][key] for key, value in metrics["percent"].items()
            }
            for count, metrics in summary["tool_counts"].items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--select-output", type=Path)
    parser.add_argument("--ours-results", type=Path)
    args = parser.parse_args()
    metadata_path = args.run_dir / "experiment_metadata.json"
    predictions_path = args.run_dir / "predictions.jsonl"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if args.select_output and metadata.get("split") != "validation":
        parser.error("--select-output is permitted only for validation runs")
    if args.ours_results and metadata.get("tool_only"):
        parser.error("--ours-results compares complete configurations and requires full evaluation")
    predictions = read_jsonl(predictions_path)
    summary, per_query = evaluate_run(metadata, predictions)
    summary["experiment_metadata_sha256"] = file_sha256(metadata_path)
    summary["predictions_sha256"] = file_sha256(predictions_path)
    if args.ours_results:
        summary["ours"] = compare_ours(args.ours_results, predictions, summary)
    selection = None
    if args.select_output:
        if summary["tool_only"]:
            selected = min(
                summary["tool_counts"],
                key=lambda count: (-summary["tool_counts"][count]["raw"]["ToolF1@1"], int(count)),
            )
            selection_criterion = "ToolF1@1"
            selection_rule = "maximum query-macro ToolF1@1, then smaller tool count"
        else:
            selected = min(
                summary["tool_counts"],
                key=lambda count: (
                    -summary["tool_counts"][count]["raw"]["RDCR@10"],
                    -summary["tool_counts"][count]["raw"]["RDCP@10"],
                    int(count),
                ),
            )
            selection_criterion = "RDCR@10"
            selection_rule = "maximum RDCR@10, then RDCP@10, then smaller tool count"
        selection = {
            "tool_count": int(selected),
            "protocol": metadata["protocol"],
            "validation_run_dir": str(args.run_dir.resolve()),
            "validation_metrics": summary["tool_counts"][selected],
            "selection_criterion": selection_criterion,
            "selection_rule": selection_rule,
            "experiment_metadata_sha256": summary["experiment_metadata_sha256"],
            "predictions_sha256": summary["predictions_sha256"],
            "evaluator_sha256": summary["evaluator_sha256"],
        }
        if args.select_output.exists():
            previous = json.loads(args.select_output.read_text(encoding="utf-8"))
            if previous != selection:
                raise ValueError("Selection output already exists with different validation evidence")
    write_json(args.run_dir / "metrics.json", summary)
    write_json(args.run_dir / "per_query_metrics.json", per_query)
    if selection is not None:
        write_json(args.select_output, selection)
    print(
        json.dumps(
            {
                "n": summary["n"],
                "failure_count": summary["failure_count"],
                "tool_counts": summary["tool_counts"],
                "selected_tool_count": selection["tool_count"] if selection else None,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
