"""Add readable summaries to fixed EasyRec clusters using catalog examples only."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.anytool.client import ChatClient, write_json
from baselines.anytool.upstream import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--api-base-url", required=True)
    parser.add_argument("--model", default="gpt-5.6-terra")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_size, args.workers) < 1:
        parser.error("Batch size and worker count must be positive")
    source = args.cluster_dir / "clusters.json"
    clusters = json.loads(source.read_text())
    originals = json.loads((args.cluster_dir / "category_descriptions.json").read_text())
    groups = [c for c in clusters if c["source"] != "explicit_confirmed_placeholder"]
    client = ChatClient(
        args.api_base_url,
        args.model,
        concurrency=args.workers,
        temperature=0,
        max_completion_tokens=4096,
    )
    source_hash = file_sha256(source)

    def label_batch(batch):
        names = [c["category_name"] for c in batch]
        function = {
            "name": "Finish",
            "description": "Return readable labels for the fixed resource clusters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clusters": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "category_name": {"type": "string", "enum": names},
                                "title": {"type": "string"},
                                "description": {"type": "string"},
                            },
                            "required": ["category_name", "title", "description"],
                        },
                    }
                },
                "required": ["clusters"],
            },
        }
        inventory = [
            {
                "category_name": c["category_name"],
                "service_count": len(c["services"]),
                "representative_apis": c["representative_apis"],
            }
            for c in batch
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "Write short navigation labels for already fixed semantic clusters of API services. "
                    "Use only the supplied catalog examples. Do not assign, move, rank, or remove any resource. "
                    "For every category copy its category_name exactly, provide a functional title of at most 80 characters "
                    "and a description of at most 350 characters. Describe capabilities supported by the examples; "
                    "do not invent missing capabilities. Call Finish for all supplied categories."
                ),
            },
            {"role": "user", "content": json.dumps(inventory, ensure_ascii=False)},
        ]
        history = []
        for _ in range(3):
            response, info = client.call(messages, [function], args.output_dir / "api_calls")
            history.append(info)
            calls = response.get("tool_calls") or []
            try:
                if len(calls) != 1 or calls[0]["function"]["name"] != "Finish":
                    raise ValueError("Call Finish exactly once")
                rows = json.loads(calls[0]["function"]["arguments"])["clusters"]
                indexed = {r["category_name"]: r for r in rows}
                if len(indexed) != len(rows) or set(indexed) != set(names):
                    raise ValueError("Labels must cover each supplied category exactly once")
                if any(
                    not isinstance(r[k], str) or not r[k].strip() or len(r[k]) > limit
                    for r in rows
                    for k, limit in (("title", 80), ("description", 350))
                ):
                    raise ValueError("Respect the title and description character limits")
                return indexed, history
            except (ValueError, KeyError, TypeError) as error:
                messages.append(response)
                for call in calls:
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": str(error)})
                if not calls:
                    messages.append({"role": "user", "content": str(error)})
        raise ValueError("Cluster labels did not pass structural validation")

    batches = [groups[i : i + args.batch_size] for i in range(0, len(groups), args.batch_size)]
    labels, calls = {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for indexed, history in executor.map(label_batch, batches):
            labels.update(indexed)
            calls.extend(history)
    if file_sha256(source) != source_hash:
        raise ValueError("Cluster structure changed during labeling")
    descriptions = {
        name: (
            labels[name]["title"] + ": " + labels[name]["description"] if name in labels else description
        )
        for name, description in originals.items()
    }
    write_json(args.output_dir / "category_descriptions.json", descriptions)
    write_json(args.output_dir / "labels.json", labels)
    write_json(
        args.output_dir / "labeling_report.json",
        {
            "source_clusters_sha256": source_hash,
            "model": args.model,
            "calls": calls,
            "labeled_clusters": len(labels),
            "unchanged_assignments": True,
            "policy": "Summaries of a few catalog examples per fixed cluster; no task queries or reference labels.",
            "descriptions_sha256": file_sha256(args.output_dir / "category_descriptions.json"),
        },
    )
    print(json.dumps({"labeled_clusters": len(labels), "model_calls": len(calls)}))


if __name__ == "__main__":
    main()
