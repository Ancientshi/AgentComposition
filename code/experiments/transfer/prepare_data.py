"""Prepare native-menu BFCL/SWE continuation data using the frozen seed-42 split."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/transfer"
ARCHIVED = ROOT / "datasets/transfer/beam_inputs.jsonl"
SPECS = {
    "bfcl": ("BFCL-executable-v1", "bfcl_executable", {"train": 161, "dev": 35, "test": 44}, 18),
    "swe": ("SWE-Skills-Bench-v2", "swe_skillsbench", {"train": 690, "dev": 60, "test": 230}, 8),
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def partition(row):
    family = row.get("task_namespace") or row["source"]
    group = str(row.get("split_group") or row["task_id"])
    bucket = int(hashlib.sha256(f"42:{family}:{group}".encode()).hexdigest()[:8], 16) % 100
    return ("test" if bucket < 20 else "dev" if bucket < 35 else "train"), group


def normalize(query):
    return " ".join(query.casefold().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--archived-inputs", type=Path, default=ARCHIVED)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--project", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    catalog_source = args.project / "experiments/agentselect_full629/prepare_external_beam.py"
    spec = importlib.util.spec_from_file_location("frozen_external_catalog", catalog_source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archived = {(row["source"], row["task_id"]): row for row in read_jsonl(args.archived_inputs)}
    if len(archived) != 274:
        raise ValueError("Expected the 274 archived BFCL/SWE test inputs")
    report = {
        "split_seed": 42,
        "split_rule": "SHA256(42:task_namespace_or_source:split_group_or_task_id), first 8 hex modulo 100; test<20, dev<35, train otherwise",
        "supervision": "All native maximum-reward tied configurations only when maximum reward > 0; equal mean across positives within each task; empty skill sets retained",
        "reference_policy": "All native maximum-reward tied configurations, including no-skill, independently maximizing each component metric",
        "inference_inputs_contain_labels": False,
        "archived_test_input_sha256": sha(args.archived_inputs),
        "catalog_code_sha256": sha(catalog_source),
        "sources": {},
    }
    all_inference, all_labels = [], []
    for alias, (source, filename, expected, configs_per_task) in SPECS.items():
        data_path = args.data_dir / (filename + ".jsonl")
        manifest_path = args.data_dir / (filename + "_manifest.json")
        original_manifest = json.loads(manifest_path.read_text())
        if sha(data_path) != original_manifest["output_sha256"]:
            raise ValueError(f"Normalized {source} data hash differs from frozen manifest")
        task_rows = defaultdict(list)
        for row in read_jsonl(data_path):
            if row["source"] != source or row.get("split") or row["grader_type"] != "native_verifier":
                raise ValueError(f"Unexpected source, split, or grader: {source}")
            task_rows[row["task_id"]].append(row)
        inputs, labels, supervised = defaultdict(list), defaultdict(list), defaultdict(list)
        groups, skills = defaultdict(set), defaultdict(set)
        queries = defaultdict(set)
        stats = {
            split: {
                "excluded_zero_max_task_ids": [],
                "positive_configurations": 0,
                "no_skill_positive_configurations": 0,
                "tasks_with_no_skill_positives": 0,
                "tasks_with_only_no_skill_positives": 0,
            }
            for split in expected
        }
        for task_id, rows in sorted(task_rows.items()):
            assignment = {partition(row) for row in rows}
            if len(rows) != configs_per_task or len(assignment) != 1:
                raise ValueError(f"Incomplete task configurations or inconsistent split: {task_id}")
            split, group = assignment.pop()
            features, outcomes = module.catalog(rows)
            if set(features) != {"source", "task_id", "query", "models", "tools"}:
                raise ValueError("Unexpected feature or label leakage")
            groups[split].add(group)
            queries[normalize(features["query"])].add(split)
            if source == "SWE-Skills-Bench-v2":
                skills[split].add(task_id.split("/")[0])
            if split == "test" and features != archived.get((source, task_id)):
                raise ValueError(f"Test prompt or inventory changed from archive: {task_id}")
            inputs[split].append(features)
            labels[split].append(outcomes)
            best = max(row["reward"] for row in outcomes["configs"])
            if best <= 0:
                stats[split]["excluded_zero_max_task_ids"].append(task_id)
                continue
            positives = [
                {"llm": row["llm"], "tools": row["tools"]}
                for row in outcomes["configs"]
                if row["reward"] == best
            ]
            tools = {entry["token"] for entry in features["tools"]}
            models = {entry["token"] for entry in features["models"]}
            if any(row["llm"] not in models or not set(row["tools"]) <= tools for row in positives):
                raise ValueError(f"Positive configuration outside native menu: {task_id}")
            empty = sum(not row["tools"] for row in positives)
            stats[split]["positive_configurations"] += len(positives)
            stats[split]["no_skill_positive_configurations"] += empty
            stats[split]["tasks_with_no_skill_positives"] += int(empty > 0)
            stats[split]["tasks_with_only_no_skill_positives"] += int(empty == len(positives))
            supervised[split].append({**features, "positives": positives})
        if {split: len(rows) for split, rows in inputs.items()} != expected:
            raise ValueError(f"Frozen split counts changed: {source}")
        if any(len(partitions) > 1 for partitions in queries.values()):
            raise ValueError(f"Duplicate normalized query across splits: {source}")
        for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
            if groups[a] & groups[b] or skills[a] & skills[b]:
                raise ValueError(f"Repository or skill overlap across {a}/{b}")
        source_report = {
            "source": source,
            "input_sha256": sha(data_path),
            "splits": {},
            "test_inputs_match_frozen_archive_exactly": True,
            "cross_split_normalized_queries": 0,
            "cross_split_groups": 0,
            "cross_split_skills": 0,
            "excluded_no_skill_positives": 0,
        }
        for split in ("train", "dev", "test"):
            input_path = args.output_dir / f"{alias}_{split}_inputs.jsonl"
            label_path = args.output_dir / f"{alias}_{split}_labels.jsonl"
            write_jsonl(input_path, inputs[split])
            write_jsonl(label_path, labels[split])
            entry = {
                "tasks": len(inputs[split]),
                "native_configurations": len(inputs[split]) * configs_per_task,
                "split_groups": len(groups[split]),
                "skills": len(skills[split]) if skills else None,
                "positive_supervision_tasks": len(supervised[split]),
                **stats[split],
                "inputs_sha256": sha(input_path),
                "labels_sha256": sha(label_path),
            }
            if split != "test":
                training_path = args.output_dir / f"{alias}_{split}.jsonl"
                write_jsonl(training_path, supervised[split])
                entry["supervision_sha256"] = sha(training_path)
            source_report["splits"][split] = entry
        report["sources"][alias] = source_report
        all_inference.extend(inputs["test"])
        all_labels.extend(labels["test"])
    write_jsonl(args.output_dir / "test_inputs.jsonl", all_inference)
    write_jsonl(args.output_dir / "test_labels.jsonl", all_labels)
    (args.output_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
