"""Explicit adapters for legacy object JSON and released flat AgentSelect JSONL."""

from __future__ import annotations

import json
from pathlib import Path
from baselines.routellm.common import file_sha256, read_jsonl


def unique_by(rows, field):
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get(field), str) or not row[field]:
            raise ValueError(f"Each source row needs an explicit {field}")
        if row[field] in result:
            raise ValueError(f"Duplicate source {field}")
        result[row[field]] = row
    return result


def load_part(root, part, source_format):
    base = Path(root) / part
    if source_format == "legacy-json":
        paths = {kind: base / kind / "merge.json" for kind in ("rankings", "agents", "questions")}
    elif source_format == "flat-jsonl":
        paths = {
            "rankings": base / "rankings.jsonl",
            "agents": base / "agents.jsonl",
            "questions": base / "queries.jsonl",
        }
    else:
        raise ValueError("Choose an explicit source format")
    sources = {
        kind: {"path": str(path.resolve()), "sha256": file_sha256(path), "bytes": path.stat().st_size}
        for kind, path in paths.items()
    }
    if source_format == "legacy-json":
        document = json.loads(paths["rankings"].read_text())
        rankings = document["rankings"]
        agents = json.loads(paths["agents"].read_text())
        questions = json.loads(paths["questions"].read_text())
        top_fields = sorted(document)
    else:
        ranking_rows = unique_by(read_jsonl(paths["rankings"]), "query_id")
        rankings = {key: row["agent_ids"] for key, row in ranking_rows.items()}
        agents = unique_by(read_jsonl(paths["agents"]), "agent_id")
        query_rows = unique_by(read_jsonl(paths["questions"]), "query_id")
        questions = {key: {"input": row["query"]} for key, row in query_rows.items()}
        top_fields = sorted(set().union(*(set(row) for row in ranking_rows.values())))
    if not isinstance(rankings, dict) or not isinstance(agents, dict) or not isinstance(questions, dict):
        raise ValueError("Source rankings, agents and questions must have explicit identity maps")
    for source in sources.values():
        if file_sha256(source["path"]) != source["sha256"]:
            raise ValueError("Source changed while it was read")
    return rankings, agents, questions, sources, top_fields
