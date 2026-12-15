#!/usr/bin/env python3
"""Map training-only retrieval positives and whole bundles to learned codes."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

from common import VERSION, read_rows, sha, validate_codes, write_json, write_rows


def run(args):
    catalog_path = args.data_dir / "catalog.json"
    codes_path = args.data_dir / "tool_codes.json"
    bundles_path = args.data_dir / "training_bundles.jsonl"
    catalog = json.loads(catalog_path.read_text())
    document = json.loads(codes_path.read_text())
    if document["catalog_sha256"] != sha(catalog_path):
        raise ValueError("Learned codes refer to a different executable catalog")
    codes = validate_codes(document, catalog)
    positives = {}
    output_bundles = []
    for bundle in read_rows(bundles_path):
        selected = [codes[index] for index in bundle["tool_indices"]]
        if [row["canonical_id"] for row in selected] != bundle["canonical_tool_order"]:
            raise ValueError("Training tool indices disagree with their catalog identities")
        sequences = [row["code_tokens"] for row in selected]
        output_bundles.append(
            {
                "query": bundle["query"],
                "canonical_tool_order": bundle["canonical_tool_order"],
                "tool_codes": sequences,
                "code_tokens": [token for sequence in sequences for token in sequence],
                "tool_count": len(selected),
            }
        )
        for row in selected:
            key = bundle["query"], row["canonical_id"]
            positives[key] = {
                "query": bundle["query"],
                "canonical_tool_order": [row["canonical_id"]],
                "tool_codes": [row["code_tokens"]],
                "code_tokens": row["code_tokens"],
                "tool_count": 1,
            }
    for name in ("alignment_train.jsonl", "bundle_train.jsonl", "lm_data_provenance.json"):
        if (args.data_dir / name).exists():
            raise ValueError("Preserve earlier LM data; prepare a fresh run")
    write_rows(args.data_dir / "alignment_train.jsonl", list(positives.values()))
    write_rows(args.data_dir / "bundle_train.jsonl", output_bundles)
    write_json(
        args.data_dir / "lm_data_provenance.json",
        {
            "version": VERSION,
            "catalog_sha256": sha(catalog_path),
            "tool_codes_sha256": sha(codes_path),
            "training_bundles_sha256": sha(bundles_path),
            "retrieval_pairs": len(positives),
            "complete_bundle_examples": len(output_bundles),
            "data_builder_sha256": sha(Path(__file__)),
            "validation_or_test_targets_used": False,
            "alignment_train_sha256": sha(args.data_dir / "alignment_train.jsonl"),
            "bundle_train_sha256": sha(args.data_dir / "bundle_train.jsonl"),
            "adaptation": "paper retrieval alignment followed by query-only successful whole-bundle SFT; no fabricated execution trajectories",
        },
    )
    print(json.dumps({"retrieval_pairs": len(positives), "bundle_examples": len(output_bundles)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    run(parser.parse_args())
