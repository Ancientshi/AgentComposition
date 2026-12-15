"""Strict, dependency-free identifiers and artifact helpers for the adapter."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re


def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip()


def query_id(query):
    return hashlib.sha256(normalize(query).encode()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    )
    temporary.replace(path)


def backbone(agent, field):
    """Read one explicitly configured scalar path; never guess M versus L."""
    keys = field.split(".")
    if any(not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key) for key in keys):
        raise ValueError("--model-field must be an explicit dotted object-field path")
    value = agent
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return ""
        value = value[key]
    if not isinstance(value, str):
        raise ValueError(
            f"Backbone field {field!r} must resolve to a string; configure its exact scalar subfield"
        )
    return value.strip()


def control_fingerprint(agent, field):
    # All metadata of the selected backbone component varies with model identity.
    # Other components, including a raw-schema modal M, must remain controlled.
    excluded = field.split(".")[0]
    return digest({key: value for key, value in agent.items() if key not in {excluded, "agent_id"}})


def split_queries(directory):
    result, sources = {}, {}
    for split in ("train", "validation", "test"):
        path = Path(directory) / f"{split}_manifest.jsonl"
        sources[split] = {"path": str(path.resolve()), "sha256": file_sha256(path)}
        result[split] = {}
        for row in read_jsonl(path):
            query = normalize(row.get("query"))
            if not query:
                raise ValueError("A frozen split contains an empty query")
            result[split].setdefault(query_id(query), query)
    if any(
        set(result[a]) & set(result[b])
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ):
        raise ValueError("Frozen split manifests overlap by normalized query")
    return result, sources
