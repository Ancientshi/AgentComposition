"""Small, dependency-free data and provenance helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

UPSTREAM_COMMIT = "2e12a31757a45c0e3d47fd6724162d7bfc22712e"
PAPER_URL = "https://arxiv.org/html/2601.21947"
UPSTREAM_URL = "https://github.com/Fwibo/ToolWeaver"
VERSION = "agentselect_toolweaver_v1"
END_ID = 128009
PROMPT_POLICY = "single_bos_query_v1"


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def read_rows(path):
    return [
        json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def fresh_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Preserve prior artifacts: output must be fresh: {path}")
    path.mkdir(parents=True, exist_ok=True)


def code_token(level, index):
    return f"<TW{level}_{index:04d}>"


def build_prompt(tokenizer, query):
    if tokenizer.bos_token != "<|begin_of_text|>":
        raise ValueError("The declared prompt requires the original Llama3 tokenizer")
    return (
        tokenizer.bos_token
        + "<|start_header_id|>user<|end_header_id|>\n\n"
        + query.strip()
        + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def validate_codes(document, catalog):
    sizes = document["codebook_sizes"]
    rows = document["tools"]
    if len(rows) != len(catalog) or any(size < 1 for size in sizes):
        raise ValueError("Code map does not cover the executable catalog")
    seen = set()
    for row, entry in zip(rows, catalog):
        codes = row["code_indices"]
        if row["canonical_id"] != entry["canonical_id"] or row["output_token"] != entry["output_token"]:
            raise ValueError("Code map/catalog ordering or executable identity changed")
        if len(codes) != len(sizes) or any(
            type(code) is not int or not 0 <= code < size for code, size in zip(codes, sizes)
        ):
            raise ValueError("Invalid hierarchical code")
        if tuple(codes) in seen:
            raise ValueError("Ambiguous code map: distinct tools share an identifier")
        seen.add(tuple(codes))
        if row["code_tokens"] != [code_token(level, code) for level, code in enumerate(codes)]:
            raise ValueError("Code token spellings do not match the fixed scheme")
    return rows


def checkpoint_files(directory):
    """Exact model/tokenizer inputs, excluding optimizer state and receipts."""
    directory = Path(directory)
    names = {
        "config.json",
        "adapter_config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "tool_codes.json",
    }
    return [
        path
        for path in sorted(directory.iterdir())
        if path.is_file()
        and (
            path.name in names
            or path.suffix == ".safetensors"
            or path.name.startswith("pytorch_model")
            and path.suffix == ".bin"
            or path.name.endswith(".index.json")
        )
    ]


def write_checkpoint_manifest(directory):
    directory = Path(directory)
    paths = checkpoint_files(directory)
    if not any(
        path.suffix == ".safetensors" or path.name.startswith("pytorch_model") and path.suffix == ".bin"
        for path in paths
    ):
        raise ValueError("A checkpoint receipt requires actual saved model weights")
    hashes = {path.name: sha(path) for path in paths}
    document = {"version": VERSION, "file_sha256": hashes, "checkpoint_fingerprint": digest(hashes)}
    write_json(directory / "checkpoint_manifest.json", document)
    return document


def verify_checkpoint_manifest(directory):
    directory = Path(directory)
    document = json.loads((directory / "checkpoint_manifest.json").read_text())
    expected = document["file_sha256"]
    if document.get("version") != VERSION or digest(expected) != document.get("checkpoint_fingerprint"):
        raise ValueError("Malformed or modified checkpoint fingerprint receipt")
    if set(expected) != {path.name for path in checkpoint_files(directory)}:
        raise ValueError("Checkpoint model/tokenizer file inventory changed after saving")
    for name, checksum in expected.items():
        if sha(directory / name) != checksum:
            raise ValueError(f"Checkpoint contents changed after saving: {name}")
    return document
