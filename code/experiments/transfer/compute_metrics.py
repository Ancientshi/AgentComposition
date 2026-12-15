"""Score generator beam rankings against all tied best native configurations."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[2]
METRIC_PATH = ROOT / "evaluation/metrics_core.py"
METRIC_SHA = "dc87ecdb9536e4c75aefae2e4c4baf3e8c0047e8c2ba9065bc67419d713b29e7"
METRICS = ("CR-Hit@1", "RDCR@1", "RDCP@1", "RDCR@10", "RDCP@10")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    result = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["source"], row["task_id"]
        if key in result:
            raise ValueError(f"Duplicate task {key} in {path}")
        result[key] = row
    return result


def config(row):
    model, tools = row["llm"], row["tools"]
    if not isinstance(model, str) or not model.startswith("<LLM_"):
        raise ValueError(f"Invalid model token: {model}")
    if tools == ["<TOOL_EMPTY>"]:
        tools = []
    if (
        not isinstance(tools, list)
        or any(not isinstance(tool, str) for tool in tools)
        or len(tools) != len(set(tools))
        or "<TOOL_EMPTY>" in tools
    ):
        raise ValueError(f"Invalid resource set: {tools}")
    return model, tuple(sorted(tools))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--predictions", action="append", required=True, metavar="METHOD=PATH")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=ROOT)
    args = parser.parse_args()
    metric_path = args.project / "evaluation/metrics_core.py"
    if sha(metric_path) != METRIC_SHA:
        raise ValueError("Archived project metric implementation changed")
    spec = importlib.util.spec_from_file_location("frozen_component_metrics", metric_path)
    metric_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metric_module)
    labels = read(args.labels)
    references = {}
    for key, row in labels.items():
        logged = {config(c): float(c["reward"]) for c in row["configs"]}
        if len(logged) != len(row["configs"]) or not logged:
            raise ValueError(f"Duplicate or missing native configurations: {key}")
        if any(not math.isfinite(reward) or not 0 <= reward <= 1 for reward in logged.values()):
            raise ValueError(f"Invalid native reward: {key}")
        maximum = max(logged.values())
        best = [c for c, reward in logged.items() if reward == maximum]
        references[key] = logged, best, maximum
    summary, per_query, inputs = [], [], {}
    for setting in args.predictions:
        method, sep, name = setting.partition("=")
        if not sep or not method or method in inputs:
            parser.error("Each predictions argument must be a unique METHOD=PATH")
        path = Path(name)
        predictions = read(path)
        if predictions.keys() != labels.keys():
            raise ValueError(f"Prediction and label task sets differ for {method}")
        inputs[method] = {"path": str(path), "sha256": sha(path)}
        grouped = defaultdict(list)
        for key, row in predictions.items():
            ranking = [config(c) for c in row["ranked"]]
            if len(ranking) != len(set(ranking)):
                raise ValueError(f"Duplicate predicted configuration: {key}")
            logged, best, maximum = references[key]
            ranked = [{"llm": c[0], "tools": list(c[1])} for c in ranking[:10]]
            gold = [{"llm": c[0], "tools": list(c[1])} for c in best]
            metrics = metric_module.evaluate(ranked, gold)
            metrics["RDCR@1"] = metrics["CompR@1"]
            metrics["RDCP@1"] = metrics["CompP@1"]
            first = ranking[0] if ranking else None
            item = {
                "method": method,
                "source": key[0],
                "task_id": key[1],
                **{name: metrics[name] for name in METRICS},
                "exact_best_config_at_1": float(first in best),
                "top1_native_reward": logged.get(first),
                "top1_has_native_log": first in logged,
                "ranked_configurations": len(ranking),
                "ranked_at_10": min(10, len(ranking)),
                "best_native_reward": maximum,
                "reference_count": len(best),
                "no_skill_reference_count": sum(not c[1] for c in best),
                "top1_no_skill": bool(first is not None and not first[1]),
            }
            per_query.append(item)
            grouped[key[0]].append(item)
        for source, rows in sorted(grouped.items()):
            rewards = [row["top1_native_reward"] for row in rows if row["top1_has_native_log"]]
            summary.append(
                {
                    "Method": method,
                    "Source": source,
                    "Queries": len(rows),
                    **{name: 100 * fmean(row[name] for row in rows) for name in METRICS},
                    "Exact-best-config@1": 100 * fmean(row["exact_best_config_at_1"] for row in rows),
                    "Top1-native-log-count": len(rewards),
                    "Top1-native-log-coverage": 100 * len(rewards) / len(rows),
                    "Top1-native-reward-conditional": 100 * fmean(rewards) if rewards else None,
                    "ranked_count_histogram": dict(
                        sorted(Counter(row["ranked_configurations"] for row in rows).items())
                    ),
                    "tasks_with_no_skill_best": sum(row["no_skill_reference_count"] > 0 for row in rows),
                    "top1_no_skill_tasks": sum(row["top1_no_skill"] for row in rows),
                }
            )
    result = {
        "metric_code_sha256": METRIC_SHA,
        "labels_sha256": sha(args.labels),
        "prediction_inputs": inputs,
        "reference_policy": "All tied maximum native reward configurations; each component metric takes its maximum over references at each rank",
        "definitions": {
            "top1": "CR-Hit@1: first predicted model matches a best reference model AND contains every resource in that same reference; this is reference recovery, not execution success",
            "RDCR@10": "At rank r: max_g (resource intersection count + model match)/(1 + reference resource count); weighted mean over ranks 1..10 with 1/log2(r+1)",
            "RDCP@10": "At rank r: max_g (resource intersection count + model match)/(1 + predicted resource count); weighted mean over ranks 1..10 with 1/log2(r+1)",
            "RDCR@1": "The rank-1 component recall only, identical to project CompR@1",
            "RDCP@1": "The rank-1 component precision only, identical to project CompP@1",
            "missing_ranks": "Zero contribution, with the fixed full ten-rank denominator",
            "aggregation": "Equal weight per test task; percentages",
            "empty_reference": "A no-skill best reference still requires its model to match; a prediction with added resources may satisfy CR-Hit@1 but is not an exact configuration match",
            "native_reward": "Only exact model plus complete resource set matches are scored; unlogged predictions remain unknown and are not assigned zero reward",
        },
        "summary_percent": summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (args.output_dir / "per_query_metrics.jsonl").open("w") as stream:
        for row in per_query:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    fields = [
        "Method",
        "Source",
        "Queries",
        *METRICS,
        "Exact-best-config@1",
        "Top1-native-log-count",
        "Top1-native-log-coverage",
        "Top1-native-reward-conditional",
    ]
    with (args.output_dir / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
