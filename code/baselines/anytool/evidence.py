"""Audit frozen AnyTool predictions and compare them with Ours and matched RAG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.toolgen import evaluate
from baselines.toolgen.evidence_summary import (
    TABLE_METRICS,
    cf_models,
    index_queries,
    paired_bootstrap,
    reference_signatures,
)


def summarize(run_dir, cf_path, comparators):
    metadata_path = run_dir / "experiment_metadata.json"
    predictions_path = run_dir / "predictions.jsonl"
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("split") != "test" or metadata.get("pilot"):
        raise ValueError("Evidence requires frozen test predictions")
    predictions = evaluate.read_jsonl(predictions_path)
    metrics, _ = evaluate.evaluate_run(metadata, predictions)
    if len(metrics["tool_counts"]) != 1:
        raise ValueError("Expected one predeclared tool budget")
    count = next(iter(metrics["tool_counts"]))
    baseline = index_queries(predictions, "AnyTool")
    cf = index_queries(evaluate.read_jsonl(cf_path), "CF cache")
    if metadata["cf_results_sha256"] != evaluate.file_sha256(cf_path):
        raise ValueError("CF cache changed after inference")
    baseline_scores = {}
    for query, row in baseline.items():
        results = row["by_tool_count"][count]["results"] if row["ok"] else []
        if row["ok"]:
            if [r["llm_token"] for r in results] != cf_models(cf[query]):
                raise ValueError("CF backbone order changed")
            tools = row["by_tool_count"][count]["tool_tokens"]
            if len(tools) > int(count) or any(set(r["tool_tokens"]) != set(tools) for r in results):
                raise ValueError("Tool budget or CF pairing changed")
        baseline_scores[query] = evaluate.score_results(results, evaluate.references_for(row))
    summary = {
        "method": "AnyTool-Retriever (adapted)",
        "n": len(predictions),
        "tool_budget": int(count),
        "protocol": metadata["protocol"],
        "baseline": evaluate.aggregate(list(baseline_scores.values())),
        "baseline_failure_count": metrics["failure_count"],
        "comparators": {},
        "audit": {
            "identical_queries_and_references": True,
            "exact_cf_order": True,
            "all_queries_in_denominator": True,
            "fixed_rank_denominator": 10,
        },
        "sources": {
            "metadata_sha256": evaluate.file_sha256(metadata_path),
            "predictions_sha256": evaluate.file_sha256(predictions_path),
            "cf_sha256": evaluate.file_sha256(cf_path),
        },
    }
    paired_rows = []
    for name, path in comparators.items():
        other = index_queries(evaluate.read_jsonl(path), name)
        if set(other) != set(baseline):
            raise ValueError(f"{name}: query sets differ")
        scores, differences = [], []
        for query, row in baseline.items():
            references = evaluate.references_for(row)
            comparator = other[query]
            if reference_signatures(references) != reference_signatures(
                evaluate.references_for(comparator)
            ):
                raise ValueError(f"{name}: reference sets differ")
            score = evaluate.score_results(
                comparator.get("results", []) if comparator.get("ok", True) else [], references
            )
            scores.append(score)
            difference = baseline_scores[query]["RDCR@10"] - score["RDCR@10"]
            differences.append(difference)
            paired_rows.append(
                {
                    "case_id": row["case_id"],
                    "comparator": name,
                    "baseline_rdcr": baseline_scores[query]["RDCR@10"],
                    "comparator_rdcr": score["RDCR@10"],
                    "delta_pp": 100 * difference,
                }
            )
        interval = paired_bootstrap(differences)
        interval["contrast"] = "AnyTool-Retriever minus " + name
        summary["comparators"][name] = {
            "metrics": evaluate.aggregate(scores),
            "paired_rdcr": interval,
            "win": sum(d > 1e-12 for d in differences),
            "tie": sum(abs(d) <= 1e-12 for d in differences),
            "loss": sum(d < -1e-12 for d in differences),
            "failure_count": sum(not r.get("ok", True) for r in other.values()),
            "source_sha256": evaluate.file_sha256(path),
        }
    return summary, paired_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cf-results", type=Path, required=True)
    parser.add_argument("--ours-results", type=Path, required=True)
    parser.add_argument("--rag-results", type=Path, required=True)
    args = parser.parse_args()
    summary, pairs = summarize(
        args.run_dir,
        args.cf_results,
        {
            "Ours": args.ours_results,
            "RAG-GPT-5.6-Terra": args.rag_results,
        },
    )
    evaluate.write_json(args.run_dir / "comparison.json", summary)
    (args.run_dir / "paired_rdcr.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pairs))
    lines = [
        "# AnyTool-Retriever comparison",
        "",
        f"Matched queries: {summary['n']}. Final tool budget: {summary['tool_budget']}.",
        "",
        "| Method | " + " | ".join(TABLE_METRICS) + " |",
        "|---|" + "---:|" * len(TABLE_METRICS),
    ]
    rows = [("AnyTool-Retriever (adapted)", summary["baseline"])] + [
        (name, data["metrics"]) for name, data in summary["comparators"].items()
    ]
    for name, values in rows:
        lines.append(
            "| " + name + " | " + " | ".join(f"{values['percent'][m]:.2f}" for m in TABLE_METRICS) + " |"
        )
    lines.extend(
        ["", "All values use a 0–100 scale. Failed queries and missing ranks contribute zero.", ""]
    )
    for name, data in summary["comparators"].items():
        ci = data["paired_rdcr"]
        lines.append(
            f"AnyTool minus {name}: RDCR@10 {ci['mean_difference']:+.2f} pp; 95% paired bootstrap CI [{ci['ci_low']:+.2f}, {ci['ci_high']:+.2f}]."
        )
    lines.extend(
        [
            "",
            "Intervals use 10,000 query-paired draws with seed 42, conditional on the saved predictions; they do not estimate training or API sampling variation.",
        ]
    )
    (args.run_dir / "comparison.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "n": summary["n"],
                "failure_count": summary["baseline_failure_count"],
                "comparisons": {
                    name: data["paired_rdcr"] for name, data in summary["comparators"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
