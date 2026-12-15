"""Evaluate variable-length generated ToolGen bundles with the original metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.toolgen.bundle_infer import VERSION, digest, validate_record
from baselines.toolgen.evaluate import (
    aggregate,
    file_sha256,
    read_jsonl,
    references_for,
    score_results,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    metadata_path = args.run_dir / "experiment_metadata.json"
    predictions_path = args.run_dir / "predictions.jsonl"
    metadata = json.loads(metadata_path.read_text())
    predictions = read_jsonl(predictions_path)
    if (
        metadata.get("schema_version") != VERSION
        or metadata.get("split") not in ("test", "validation")
        or metadata.get("protocol", {}).get("version") != VERSION
    ):
        raise ValueError("Require the completed task-adapted ToolGen bundle run")
    ids = [row.get("case_id") for row in predictions]
    if (
        ids != metadata.get("expected_case_ids")
        or len(ids) != len(set(ids))
        or len(ids) != metadata.get("num_cases")
    ):
        raise ValueError("Require every manifested query in the frozen order")
    experiment_sha256 = digest(metadata)
    values, per_query, failures, counts = [], [], [], {}
    for row in predictions:
        validate_record(row, row, experiment_sha256)
        if row["ok"]:
            bundle = row["generated_bundle"]
            if (
                not metadata["protocol"]["min_tools"]
                <= bundle["tool_count"]
                <= metadata["protocol"]["max_tools"]
            ):
                raise ValueError("Prediction exceeds its immutable generated-bundle budget")
            counts[str(bundle["tool_count"])] = counts.get(str(bundle["tool_count"]), 0) + 1
        else:
            failures.append({"case_id": row["case_id"], "error": row.get("error")})
        metrics = score_results(row["results"] if row["ok"] else [], references_for(row))
        values.append(metrics)
        per_query.append(
            {
                "case_id": row["case_id"],
                "query": row["query"],
                "metrics": metrics,
                "tool_count": row.get("tool_count"),
                "ok": row["ok"],
            }
        )
    metrics = aggregate(values)
    summary = {
        "schema_version": VERSION,
        "method": "ToolGen adapted for bundle recommendation",
        "split": metadata["split"],
        "protocol": metadata["protocol"],
        **metrics,
        "failure_count": len(failures),
        "failures": failures,
        "tool_count_distribution": counts,
        "experiment_metadata_sha256": file_sha256(metadata_path),
        "predictions_sha256": file_sha256(predictions_path),
        "evaluator_sha256": file_sha256(Path(__file__)),
        "metric_implementation_sha256": file_sha256(ROOT / "training/critic/stage2/core.py"),
        "reference_policy": "Same complete references; original core.ranked_metrics; all manifested queries included",
        "parameter_selection_performed": False,
    }
    write_json(args.run_dir / "metrics.json", summary)
    write_json(args.run_dir / "per_query_metrics.json", per_query)
    print(
        json.dumps(
            {
                "n": summary["n"],
                "failures": len(failures),
                "percent": summary["percent"],
                "tool_count_distribution": counts,
            }
        ),
        flush=True,
    )
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
