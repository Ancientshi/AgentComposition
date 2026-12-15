#!/usr/bin/env python3
"""Run the existing Text2Bundle decoder with an external, target-blind manifest."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

from rag_top10 import configure_imports, load_evidence


def file_sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def run_with_resume(args, b5, runner):
    manifest, rows = load_evidence(args.source_experiment)
    b5.reference_inputs = lambda source: (manifest, rows)
    provenance = {
        "source_sha256": b5.file_digest(args.source_experiment / "results.jsonl"),
        "manifest_sha256": b5.file_digest(args.source_experiment / "sample_manifest.jsonl"),
        "train_config_sha256": b5.file_digest(args.train_dir / "config.json"),
        "checkpoint_sha256": b5.file_digest(args.train_dir / "best_model.pt"),
        "training_jsonl_sha256": file_sha256(args.training_jsonl) if args.training_jsonl else None,
        "easyrec_model_dir": str(args.easyrec_model_dir) if args.easyrec_model_dir else None,
        "easyrec_code_dir": str(args.easyrec_code_dir) if args.easyrec_code_dir else None,
        "limit": args.limit,
        "diagnostic_allow_overlap": args.diagnostic_allow_overlap,
        "code_sha256": {Path(p).name: b5.file_digest(p) for p in (__file__, runner.__file__)},
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provenance_path = out / "wrapper_config.json"
        if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
            raise ValueError("Text2Bundle resume requires the same source and checkpoint")
        b5.write_json(provenance_path, provenance)
        decode = runner.beam_decode

        def decode_or_resume(model, runtime, record, device, b3):
            sid = manifest[record.row_index]["sample_id"]
            path = out / "per_sample" / f"{sid}.json"
            if not path.is_file():
                return decode(model, runtime, record, device, b3)
            cached = json.loads(path.read_text())
            config = json.loads((out / "config.json").read_text())
            if cached["dataset_example"]["sample_id"] != sid or cached["config_sha256"] != b5.digest(
                config
            ):
                raise ValueError(f"Cached Text2Bundle result has different provenance: {sid}")
            indexes = {
                record.candidate_surface_by_tool_id[tid]: i
                for i, tid in enumerate(record.candidate_tool_ids)
            }
            return [
                ([indexes[token] for token in bundle["tool_tokens"]], bundle["beam_score"])
                for bundle in cached["results"]
            ]

        runner.beam_decode = decode_or_resume
        runner.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--source-experiment", type=Path, required=True)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--diagnostic-allow-overlap", action="store_true")
    parser.add_argument(
        "--training-jsonl", type=Path, help="Same archived training file at its current path"
    )
    parser.add_argument("--easyrec-model-dir", type=Path)
    parser.add_argument("--easyrec-code-dir", type=Path)
    args = parser.parse_args()
    configure_imports(args.project_root)
    import baseline5_run_infer_rag_gpt as b5

    b5.ensure_env_cuda_library()
    import baseline3_infer_top10 as runner
    import baseline3_train_text2bundle_agent_adapted as training
    import baseline_top10_common as common

    b5.DEFAULT_SOURCE = args.source_experiment
    # The original decoder's final call opens gold labels. Scoring is a separate stage.
    common.evaluate = lambda output, records, expected: None
    if args.training_jsonl is not None:
        configured_path = json.loads((args.train_dir / "config.json").read_text())["data_path"]
        original_load = training.load_jsonl

        def load_training(path):
            actual = args.training_jsonl if path == configured_path else path
            return original_load(str(actual))

        training.load_jsonl = load_training
    if args.easyrec_model_dir or args.easyrec_code_dir:
        original_encoder = training.EasyRecTextEncoder

        def load_encoder(model_dir, code_dir, *rest):
            return original_encoder(
                str(args.easyrec_model_dir or model_dir), str(args.easyrec_code_dir or code_dir), *rest
            )

        training.EasyRecTextEncoder = load_encoder
    sys.argv[1:] = [
        "--train_dir",
        str(args.train_dir),
        "--experiment_dir",
        str(args.output_dir),
        "--limit",
        str(args.limit),
    ]
    if args.diagnostic_allow_overlap:
        sys.argv.append("--diagnostic_allow_overlap")
    run_with_resume(args, b5, runner)


if __name__ == "__main__":
    main()
