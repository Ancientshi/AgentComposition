#!/usr/bin/env python3
"""Prepare both text-only rankers from the original CF TF-IDF inventory."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import re
import shutil
import sys
import tempfile

import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.routellm.common import file_sha256, normalize, read_jsonl, write_json, write_jsonl


def benchmark_token(name):
    if name.startswith("<LLM_") and name.endswith(">"):
        return name
    return "<LLM_" + re.sub(r"\s", "_", name.strip()) + ">"


def description_text(profile):
    fields = [profile["description"], *profile["strengths"], *profile["source_evidence"]]
    text = " ".join(fields)
    names = {profile["llm"], profile["canonical_id"]}
    for name in names.copy():
        names.update({name.replace("__", "/"), name.replace("/", "__")})
    for name in sorted(filter(None, names), key=lambda value: (-len(value), value)):
        text = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", " ", text, flags=re.IGNORECASE)
    return normalize(text)


def remap_positive_rows(source, target, old_catalog, new_catalog):
    old_tokens = {row["model_id"]: row["output_token"] for row in old_catalog}
    new_ids = {row["output_token"]: row["model_id"] for row in new_catalog}
    report = {}
    for split in ("train", "validation"):
        path = source / f"{split}_positives.jsonl"
        filtered, excluded = [], Counter()
        dropped_queries = 0
        rows = read_jsonl(path)
        for row in rows:
            tokens = [old_tokens[value] for value in row["positive_model_ids"]]
            excluded.update(token for token in tokens if token not in new_ids)
            positives = sorted(new_ids[token] for token in tokens if token in new_ids)
            if not positives:
                dropped_queries += 1
                continue
            filtered.append(
                {
                    "query_id": row["query_id"],
                    "positive_model_ids": positives,
                    "label_kind": row["label_kind"],
                }
            )
        write_jsonl(target / path.name, filtered)
        report[split] = {
            "source_queries": len(rows),
            "retained_queries": len(filtered),
            "queries_without_an_in_inventory_positive": dropped_queries,
            "positives_excluded_by_exact_token": dict(excluded),
            "positives_retained": sum(len(row["positive_model_ids"]) for row in filtered),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-data", type=Path, required=True)
    parser.add_argument("--cf-inventory", type=Path, required=True)
    parser.add_argument("--cf-cache", type=Path, required=True)
    parser.add_argument("--cf-checkpoint", type=Path, required=True)
    parser.add_argument("--cf-service", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a fresh aligned preparation directory")

    snapshot = json.loads(args.cf_inventory.read_text())
    profiles = snapshot["profiles"]
    for path in (args.cf_checkpoint, args.cf_service):
        if file_sha256(path) != snapshot["source_files_sha256"][path.name]:
            raise ValueError(f"Original CF source differs from the full-ranking snapshot: {path.name}")
    cache_files = {
        name: args.cf_cache / name
        for name in ("a_ids.json", "q_vectorizer.pkl", "model_vectorizer.pkl", "A_model_content.npy")
    }
    item_ids = json.loads(cache_files["a_ids.json"].read_text())
    if set(item_ids) != set(profiles) or len(item_ids) != len(profiles):
        raise ValueError("Original CF TF-IDF cache rows and full candidate inventory differ")
    catalog = [
        {
            "model_id": index,
            "name": profiles[item]["llm"],
            "output_token": benchmark_token(profiles[item]["llm"]),
            "cf_item_id": item,
        }
        for index, item in enumerate(item_ids)
    ]
    if len({row["output_token"] for row in catalog}) != len(catalog):
        raise ValueError("The full CF model inventory contains ambiguous benchmark tokens")

    prior = json.loads((args.prior_data / "preparation.json").read_text())
    for name, expected in prior["outputs_sha256"].items():
        if file_sha256(args.prior_data / name) != expected:
            raise ValueError(f"The prior split/supervision artifact changed: {name}")
    queries = read_jsonl(args.prior_data / "queries.jsonl")
    with cache_files["q_vectorizer.pkl"].open("rb") as stream:
        query_vectorizer = pickle.load(stream)
    with cache_files["model_vectorizer.pkl"].open("rb") as stream:
        model_vectorizer = pickle.load(stream)
    query_features = (
        query_vectorizer.transform([normalize(row["query"]) for row in queries])
        .toarray()
        .astype(np.float32)
    )
    model_features = (
        model_vectorizer.transform([description_text(profiles[item]) for item in item_ids])
        .toarray()
        .astype(np.float32)
    )
    original_features = np.load(cache_files["A_model_content.npy"], allow_pickle=False, mmap_mode="r")
    if original_features.shape != model_features.shape:
        raise ValueError("Reused model TF-IDF vectorizer has different feature dimensions than CF")

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        staging = Path(temporary) / "aligned"
        data = staging / "data"
        features = staging / "features"
        data.mkdir(parents=True)
        features.mkdir()
        shutil.copyfile(args.prior_data / "queries.jsonl", data / "queries.jsonl")
        write_json(data / "model_catalog.json", catalog)
        old_catalog = json.loads((args.prior_data / "model_catalog.json").read_text())
        split_audit = remap_positive_rows(args.prior_data, data, old_catalog, catalog)
        preparation = {
            "schema_version": "routellm-aligned-cf-tfidf-v1",
            "objective": "multi_positive_ce",
            "positive_policy": "Uniform over previous recorded positive backbones inside the exact original CF catalogue. Outside-catalogue positives are excluded from train/validation, with no aliasing. No test reference is used here.",
            "model_vocabulary_policy": "Exact 231 candidates from the original CF checkpoint and full ranking snapshots",
            "manifest_sources": prior["manifest_sources"],
            "prior_preparation_sha256": file_sha256(args.prior_data / "preparation.json"),
            "cf_inventory_sha256": file_sha256(args.cf_inventory),
            "cf_checkpoint_sha256": file_sha256(args.cf_checkpoint),
            "supervision_audit": split_audit,
            "outputs_sha256": {path.name: file_sha256(path) for path in data.iterdir()},
        }
        write_json(data / "preparation.json", preparation)
        np.save(features / "queries.npy", query_features, allow_pickle=False)
        np.save(features / "models.npy", model_features, allow_pickle=False)
        write_json(features / "query_ids.json", [row["query_id"] for row in queries])
        metadata = {
            "feature_family": "tfidf",
            "query_input_policy": "query_only",
            "model_input_policy": "model_profile_only",
            "profile_policy": "Original CF model TF-IDF vocabulary and IDF, applied to descriptions, strengths and evidence. Explicit name and canonical-ID fields and their literal occurrences are omitted. Names and item IDs index labels and output only.",
            "weights_sha256": {
                name: file_sha256(cache_files[name])
                for name in ("q_vectorizer.pkl", "model_vectorizer.pkl")
            },
            "encoder_code_sha256": {
                "aligned_prepare": file_sha256(__file__),
                "original_cf_service": file_sha256(args.cf_service),
            },
            "original_profile_cache_sha256": file_sha256(cache_files["A_model_content.npy"]),
            "cf_item_order_sha256": file_sha256(cache_files["a_ids.json"]),
            "queries_sha256": file_sha256(data / "queries.jsonl"),
            "matrix_sha256": file_sha256(features / "queries.npy"),
            "ids_sha256": file_sha256(features / "query_ids.json"),
            "model_matrix_sha256": file_sha256(features / "models.npy"),
            "model_catalog_sha256": file_sha256(data / "model_catalog.json"),
            "query_dimensions": list(query_features.shape),
            "model_dimensions": list(model_features.shape),
            "model_rows_different_from_original_cf": int(
                np.any(original_features != model_features, axis=1).sum()
            ),
            "empty_model_feature_rows": int((np.count_nonzero(model_features, axis=1) == 0).sum()),
            "scikit_learn_version": sklearn.__version__,
        }
        write_json(features / "encoder_metadata.json", metadata)
        staging.replace(args.output_dir)
    print(
        json.dumps(
            {
                "queries": list(query_features.shape),
                "models": list(model_features.shape),
                "supervision": split_audit,
                "empty_model_rows": metadata["empty_model_feature_rows"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
