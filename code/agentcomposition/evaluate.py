"""Evaluate a predict.py JSONL file against query-matched reference bundles."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
import sys

from evaluation.metrics_core import evaluate

METRICS = (
    "ToolR@1",
    "Tool-Hit@10",
    "CompR@1",
    "CR-Hit@1",
    "CR-Hit@10",
    "CR-MRR@10",
    "RDCR@10",
    "RDCP@10",
)


def indexed(path, field):
    rows = {}
    with path.open(encoding="utf-8-sig") as source:
        for i, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = row.get("query_id")
            if type(key) not in (str, int) or not str(key).strip() or str(key) in rows:
                raise ValueError(f"{path}, line {i} needs a unique query_id")
            if not isinstance(row.get(field), list):
                raise ValueError(f"{path}, line {i} needs a {field} list")
            rows[str(key)] = row[field]
    if not rows:
        raise ValueError(f"Empty file: {path}")
    return rows


def config(item):
    model = item.get("llm", item.get("llm_token"))
    tools = item.get("tools", item.get("tool_tokens"))
    if not isinstance(model, str) or not model or not isinstance(tools, list):
        raise ValueError("A configuration needs a model and a list of tool identifiers")
    if not all(isinstance(t, str) and t for t in tools) or len(tools) != len(set(tools)):
        raise ValueError("Tool identifiers must be distinct strings")
    return {"llm": model, "tools": tools}


def summarize(predictions, references):
    if predictions.keys() != references.keys():
        raise ValueError("Both files must cover the same set of query IDs")
    values = []
    for key, candidates in predictions.items():
        if not references[key]:
            raise ValueError(f"Missing references for {key}")
        ranked = []
        seen = set()
        for rank, item in enumerate(candidates[:10], 1):
            if item.get("rank", rank) != rank:
                raise ValueError(f"Unexpected rank for {key}. List candidates in rank order")
            row = config(item)
            signature = (row["llm"], frozenset(row["tools"]))
            ranked.append(None if signature in seen else row)
            seen.add(signature)
        values.append(evaluate(ranked, [config(r) for r in references[key]]))
    return [len(values), *(f"{100 * fmean(row[k] for row in values):.4f}" for k in METRICS)]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--predictions", type=Path, required=True)
    cli.add_argument("--references", type=Path, required=True)
    args = cli.parse_args()
    try:
        summary = summarize(indexed(args.predictions, "results"), indexed(args.references, "references"))
    except (ValueError, OSError, AttributeError) as exc:
        cli.error(str(exc))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["queries", *METRICS])
    writer.writerow(summary)


if __name__ == "__main__":
    main()
