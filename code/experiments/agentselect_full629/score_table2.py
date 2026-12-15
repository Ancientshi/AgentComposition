#!/usr/bin/env python3
"""Score complete AgentSelect methods against the separate archived labels."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
from statistics import fmean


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
PREDICTIONS = {
    "Component-Ret": "baselines/component_ret_table2/results.jsonl",
    "Bundle-Ret": "baselines/bundle_ret/results.jsonl",
    "Text2Bundle": "predictions/text2bundle/results.jsonl",
    "DDBC-Adapt": "predictions/ddbc_adapt/results.jsonl",
    "RAG-Llama": "predictions/rag_llama/results.jsonl",
    "RAG-GPT-5.6-Luna": "api/full/gpt-5.6-luna/results.jsonl",
    "RAG-GPT-5.6-Terra": "api/full/gpt-5.6-terra/results.jsonl",
    "RAG-GPT-5.6-Sol": "api/full/gpt-5.6-sol/results.jsonl",
    "RAG-GPT-5.4": "api/full/gpt-5.4-2026-03-05/results.jsonl",
    "RAG-GPT-5.4-mini": "api/full/gpt-5.4-mini-2026-03-17/results.jsonl",
    "RAG-GPT-5.4-nano": "api/full/gpt-5.4-nano-2026-03-17/results.jsonl",
    "RAG-DeepSeek-V4-Pro": "api/full/deepseek-ai_DeepSeek-V4-Pro/results.jsonl",
    "RAG-Qwen3.8-27B": "api/full/Qwen_Qwen3.8-27B/results.jsonl",
    "RAG-Kimi-K2.6": "api/full/Pro_moonshotai_Kimi-K2.6/results.jsonl",
    "Ours": "ours/final/ours_predictions.jsonl",
}


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_csv(path, fields, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def score_file(path, samples, gold, parser, evaluate):
    scored = {}
    for record in jsonl(path):
        binding = record.get("dataset_example") or record
        sample_id = binding.get("sample_id", binding.get("query_id"))
        sample = samples[sample_id]
        qid = binding.get("qid", binding.get("source_qid"))
        if qid is None and "sample_id" not in binding and "query_id" in binding:
            qid = sample["qid"]
        if str(qid) != str(sample["qid"]) or sample_id in scored:
            raise ValueError(f"Incorrect or duplicate query binding in {path}: {sample_id}")
        if "query" in record and record["query"] != sample["query"]:
            raise ValueError(f"Query text changed in {path}: {sample_id}")
        candidates = [{"llm": llm, "tools": tools} for llm, tools in parser.get_candidates(record)[:10]]
        scored[sample_id] = evaluate(candidates, [gold[sample_id]])
    if scored.keys() != samples.keys():
        raise ValueError(f"Incomplete cohort in {path}: {len(scored)}/{len(samples)}")
    return scored


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    evaluation = Path(__file__).resolve().parents[2] / "evaluation"
    cli.add_argument(
        "--parser", type=Path, default=evaluation / "reference/exp3/evaluate_ranked_recall_baseline4.py"
    )
    cli.add_argument("--metrics", type=Path, default=evaluation / "metrics_core.py")
    cli.add_argument("--ours-file", type=Path)
    cli.add_argument("--score-dir", type=Path)
    args = cli.parse_args()
    parser, evaluate = module(args.parser), module(args.metrics).evaluate
    root = args.root
    manifest = jsonl(root / "data/sample_manifest.jsonl")
    samples = {row["sample_id"]: row for row in manifest}
    labels = json.loads((root / "data/labels.json").read_text())
    if len(manifest) != len(samples) or len(samples) != 629 or labels.keys() != samples.keys():
        raise ValueError("Expected the same 629 unique queries in the manifest and labels")
    gold = {}
    for sid, sample in samples.items():
        if str(labels[sid]["qid"]) != str(sample["qid"]):
            raise ValueError(f"Mismatched label binding: {sid}")
        llm, tools = parser.parse_agent_text(labels[sid]["target"])
        if not llm:
            raise ValueError(f"No model in archived target: {sid}")
        gold[sid] = {"llm": llm, "tools": tools}

    methods, by_query = [], []
    for name, relative in PREDICTIONS.items():
        path = args.ours_file if name == "Ours" and args.ours_file else root / relative
        if name == "Ours" and args.ours_file and not path.is_file():
            raise FileNotFoundError(path)
        if not path.is_file():
            continue
        result = score_file(path, samples, gold, parser, evaluate)
        methods.append(
            {
                "Method": name,
                "Queries": len(result),
                **{
                    metric: round(100 * fmean(row[metric] for row in result.values()), 4)
                    for metric in METRICS
                },
            }
        )
        by_query.extend(
            {"Method": name, "sample_id": sid, **{metric: result[sid][metric] for metric in METRICS}}
            for sid in samples
        )
    dest = args.score_dir or root / "evaluation"
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "table2_agentselect_full629.csv", ("Method", "Queries", *METRICS), methods)
    write_csv(dest / "per_query.csv", ("Method", "sample_id", *METRICS), by_query)
    print(
        json.dumps({"scored": [row["Method"] for row in methods], "expected_methods": len(PREDICTIONS)})
    )


if __name__ == "__main__":
    main()
