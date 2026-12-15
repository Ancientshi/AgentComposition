"""Separate external beam-search inputs from logged outcomes on frozen holdouts."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


SOURCES = {
    "BFCL-executable-v1": ("bfcl_executable.jsonl", 44, 18),
    "SWE-Skills-Bench-v2": ("swe_skillsbench.jsonl", 230, 8),
}


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def token_slug(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")


def model_token(row):
    model = token_slug(row["model"])
    if row["source"] == "SWE-Skills-Bench-v2":
        model += "__" + token_slug(row["harness"])
    return f"<LLM_{model}>"


def resource_token(profile, kind):
    return f"<<{kind}_{token_slug(profile['name'])}>>"


def catalog(rows):
    first = rows[0]
    models, tools, configs = {}, {}, {}
    for row in rows:
        if row["query"] != first["query"] or row["grader_type"] != "native_verifier":
            raise ValueError(f"Inconsistent query or grader for {first['task_id']}")
        token = model_token(row)
        descriptor = {
            "token": token,
            "description": f"{row['model_description']} | Harness: {row['harness']}",
        }
        if models.setdefault(token, descriptor) != descriptor:
            raise ValueError(f"Ambiguous model/harness token: {token}")
        selected_tools = []
        for kind, profiles in (("tool", row["tools"]), ("skill", row["skills"])):
            for profile in profiles:
                resource = resource_token(profile, kind)
                entry = {"token": resource, "description": profile["description"]}
                if tools.setdefault(resource, entry) != entry:
                    raise ValueError(f"Ambiguous resource token: {resource}")
                selected_tools.append(resource)
        if len(selected_tools) != len(set(selected_tools)):
            raise ValueError("Duplicate resources in one logged configuration")
        key = (token, tuple(sorted(selected_tools)))
        if key in configs:
            raise ValueError(f"Duplicate logged configuration: {first['task_id']} {key}")
        reward = float(row["reward"])
        if not 0.0 <= reward <= 1.0:
            raise ValueError(f"Invalid native reward for {first['task_id']}")
        configs[key] = {"llm": token, "tools": selected_tools, "reward": reward}
    identity = {"source": first["source"], "task_id": first["task_id"]}
    return (
        {
            **identity,
            "query": first["query"],
            "models": [models[k] for k in sorted(models)],
            "tools": list(tools.values()),
        },
        {**identity, "configs": [configs[k] for k in sorted(configs)]},
    )


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--holdout-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    expected = defaultdict(list)
    for row in jsonl(args.holdout_predictions):
        if row["source"] in SOURCES:
            if len(row["rewards"]) != 1:
                raise ValueError("BFCL and SWE held-out configurations must have a single logged trial")
            expected[row["source"], row["task_id"]].extend(row["rewards"])

    inputs, labels, summary = [], [], {}
    for source, (filename, num_tasks, configs_per_task) in SOURCES.items():
        task_rows = defaultdict(list)
        for row in jsonl(args.data_dir / filename):
            if row["source"] != source:
                raise ValueError(f"Unexpected source in {filename}: {row['source']}")
            if (source, row["task_id"]) in expected:
                task_rows[row["task_id"]].append(row)
        if len(task_rows) != num_tasks or set(task_rows) != {t for s, t in expected if s == source}:
            raise ValueError(f"Unexpected {source} held-out tasks")
        for task, rows in sorted(task_rows.items()):
            if len(rows) != configs_per_task or sorted(r["reward"] for r in rows) != sorted(
                expected[source, task]
            ):
                raise ValueError(f"Logged rewards changed for {source} {task}")
            features, outcomes = catalog(rows)
            inputs.append(features)
            labels.append(outcomes)
        summary[source] = {"tasks": num_tasks, "logged_configurations": num_tasks * configs_per_task}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "beam_inputs.jsonl", inputs)
    write_jsonl(args.output_dir / "beam_labels.jsonl", labels)
    summary["holdout_predictions_sha256"] = hashlib.sha256(
        args.holdout_predictions.read_bytes()
    ).hexdigest()
    (args.output_dir / "input_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
