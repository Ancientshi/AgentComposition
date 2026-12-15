"""Generate one task-adapted ToolGen bundle and pair it with frozen CF models.

The model receives only query text. It greedily emits distinct atomic tool IDs
and an end token; the resulting whole bundle is paired with the cached CF
Top10 in its original order. Reference configurations are retained for later
CPU evaluation and never enter the generation prompt or decoder decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.baseline1_run_component_retrieve_baseline import _write_json, _write_jsonl_atomic
from baselines.toolgen.infer import (
    TURN_END_TOKEN_ID,
    configure_tokenizer,
    file_hash,
    functional_catalog,
    load_cases,
    load_cf_cache,
    prepare_atomic_mapping,
)
from baselines.toolgen.train import build_prompt

VERSION = "toolgen_taskadapted_autoregressive_bundle_v1"


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def allowed_bundle_tokens(generated, atomic_ids, end_id, min_tools, max_tools):
    """Return structural constraints only; reference labels are not arguments."""
    if (
        end_id in generated
        or len(generated) != len(set(generated))
        or not set(generated) <= set(atomic_ids)
    ):
        raise ValueError("The decoder prefix contains invalid or repeated tool IDs")
    if len(generated) > max_tools:
        raise ValueError("Generated prefix exceeds the unchanged tool-count budget")
    if len(generated) == max_tools:
        return [end_id]
    allowed = [token for token in atomic_ids if token not in set(generated)]
    if len(generated) >= min_tools:
        allowed.append(end_id)
    if not allowed:
        raise ValueError("No valid continuation remains")
    return allowed


def generate_bundle(model, tokenizer, query, atomic_mapping, *, min_tools, max_tools, max_input_tokens):
    import torch

    if tokenizer.eos_token_id != TURN_END_TOKEN_ID:
        raise ValueError("Require the original Llama3 turn-end token")
    prompt = build_prompt(tokenizer, query)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    prefix_length = encoded["input_ids"].shape[1]
    if prefix_length > max_input_tokens:
        raise ValueError("Complete query exceeds the frozen input budget; no truncation is permitted")
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    atomic_ids = tuple(atomic_mapping)

    def allowed_tokens(batch_id, input_ids):
        if batch_id != 0:
            raise ValueError("One whole bundle is generated per query")
        generated = input_ids[prefix_length:].tolist()
        return allowed_bundle_tokens(generated, atomic_ids, TURN_END_TOKEN_ID, min_tools, max_tools)

    with torch.inference_mode():
        output = model.generate(
            **encoded,
            do_sample=False,
            num_beams=1,
            num_return_sequences=1,
            max_new_tokens=max_tools + 1,
            eos_token_id=TURN_END_TOKEN_ID,
            pad_token_id=TURN_END_TOKEN_ID,
            prefix_allowed_tokens_fn=allowed_tokens,
            use_cache=True,
        )
    continuation = output[0, prefix_length:].tolist()
    if (
        not continuation
        or continuation[-1] != TURN_END_TOKEN_ID
        or TURN_END_TOKEN_ID in continuation[:-1]
    ):
        raise ValueError("Bundle generation did not terminate with exactly one turn-end token")
    tool_ids = continuation[:-1]
    if (
        not min_tools <= len(tool_ids) <= max_tools
        or len(tool_ids) != len(set(tool_ids))
        or not set(tool_ids) <= set(atomic_mapping)
    ):
        raise ValueError("Generated bundle violates its frozen vocabulary or cardinality constraints")
    tools = [atomic_mapping[token]["output_token"] for token in tool_ids]
    if len(tools) != len(set(tools)):
        raise ValueError("Generated identifiers map to duplicate executable tools")
    return {
        "tool_tokens": tools,
        "tool_order": tools,
        "atomic_tokens": [atomic_mapping[token]["atomic_token"] for token in tool_ids],
        "generated_token_ids": continuation,
        "tool_count": len(tools),
        "prompt_token_count": prefix_length,
        "prompt_token_ids_sha256": digest(encoded["input_ids"][0].tolist()),
        "end_policy": "EOT is model-selectable after min_tools; forced at max_tools",
        "end_at_tool_cap": len(tools) == max_tools,
    }


def validate_record(record, case, experiment_sha256):
    if (
        any(
            record.get(key) != case[key] for key in ("case_id", "query", "references", "dataset_example")
        )
        or record.get("experiment_sha256") != experiment_sha256
        or record.get("ok") not in (True, False)
    ):
        raise ValueError("Saved bundle prediction has different immutable inputs or protocol")
    if record["ok"]:
        bundle = record.get("generated_bundle", {})
        tools = bundle.get("tool_order")
        models = [row["token"] for row in record.get("cf_llm_ranking", [])]
        results = record.get("results", [])
        if (
            not isinstance(tools, list)
            or not tools
            or len(set(tools)) != len(tools)
            or len(models) != 10
            or len(set(models)) != 10
            or len(results) != 10
        ):
            raise ValueError("Saved successful query lacks its bundle or exact CF Top10")
        if bundle.get("tool_count") != len(tools) or bundle.get("tool_tokens") != tools:
            raise ValueError("Saved generated-bundle count or ordered-tool aliases disagree")
        if any(
            result.get("rank") != rank
            or result.get("llm_token") != model
            or result.get("tool_tokens") != tools
            for rank, (model, result) in enumerate(zip(models, results), 1)
        ):
            raise ValueError("Saved outputs changed the generated bundle or CF pairing order")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--cf-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-tools", type=int, default=1)
    parser.add_argument("--max-tools", type=int, default=6)
    parser.add_argument("--max-input-tokens", type=int, default=8185)
    parser.add_argument("--expected-cases", type=int, default=100)
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--retry-failures", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if (
        not 1 <= args.min_tools <= args.max_tools <= 6
        or args.expected_cases < 1
        or args.num_shards < 1
        or not 0 <= args.shard_index < args.num_shards
    ):
        parser.error("Invalid tool budget, case count, or shard setting")
    catalog_path = args.data_dir / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    manifest = args.data_dir / f"{args.split}_manifest.jsonl"
    cases = load_cases(manifest)
    if len(cases) != args.expected_cases:
        raise ValueError(f"Expected {args.expected_cases} complete frozen queries, got {len(cases)}")
    cf = load_cf_cache(args.cf_results)
    if any(case["query"] not in cf or len(cf[case["query"]]) != 10 for case in cases):
        raise ValueError("Every manifested query requires the unchanged CF Top10")
    training_path = args.model_dir / "training_provenance.json"
    training = json.loads(training_path.read_text())
    if (
        training.get("stage") != "bundle_sft"
        or training.get("status") != "completed"
        or training.get("catalog_sha256") != file_hash(catalog_path)
    ):
        raise ValueError("Require the completed bundle-SFT checkpoint and unchanged atomic catalog")
    if json.loads((args.model_dir / "catalog.json").read_text()) != catalog:
        raise ValueError("Checkpoint vocabulary mapping differs from the prepared catalog")
    config = json.loads((args.model_dir / "config.json").read_text())
    context_window = config.get("max_position_embeddings")
    if (
        type(context_window) is not int
        or not 1 <= args.max_input_tokens <= context_window - args.max_tools - 1
    ):
        raise ValueError(
            "Complete input plus whole bundle and EOT must fit the checkpoint context window"
        )
    protocol = {
        "version": VERSION,
        "model_dir": str(args.model_dir.resolve()),
        "catalog_sha256": file_hash(catalog_path),
        "preparation_sha256": file_hash(args.data_dir / "preparation.json"),
        "training_provenance_sha256": file_hash(training_path),
        "model_config_sha256": file_hash(args.model_dir / "config.json"),
        "inference_code_sha256": file_hash(Path(__file__)),
        "generation": "One greedy autoregressive complete tool bundle; num_beams=1; do_sample=False",
        "min_tools": args.min_tools,
        "max_tools": args.max_tools,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_tools + 1,
        "model_context_window": context_window,
        "query_only": True,
        "rag": False,
        "critic_used": False,
        "separate_tool_ranking_used": False,
        "cf_topk": 10,
        "pairing": "One complete generated bundle crossed with frozen CF Top10 in original order",
        "turn_end_token_id": TURN_END_TOKEN_ID,
        "decoding_constraints": "Functional atomic IDs only; no repeats; EOT allowed after min_tools and forced at max_tools",
        "input_policy": "Pinned upstream single-BOS query-only prompt, no truncation",
        "functional_resource_count": len(functional_catalog(catalog)),
    }
    metadata = {
        "schema_version": VERSION,
        "split": args.split,
        "protocol": protocol,
        "num_cases": len(cases),
        "expected_case_ids": [case["case_id"] for case in cases],
        "cases_manifest_sha256": file_hash(manifest),
        "cf_results_sha256": file_hash(args.cf_results),
        "references_used_for_generation": False,
    }
    experiment_sha256 = digest(metadata)
    if args.check_inputs:
        print(json.dumps({"experiment_sha256": experiment_sha256, **metadata}, indent=2))
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output_dir / "experiment_metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError("Output directory belongs to different immutable bundle inputs or protocol")
    _write_json(str(metadata_path), metadata)
    directory = args.output_dir / "per_sample"
    directory.mkdir(exist_ok=True)
    if args.merge_only:
        wanted = [directory / f"{case['case_id']}.json" for case in cases]
        if set(directory.glob("*.json")) != set(wanted):
            raise ValueError("Refuse to merge incomplete or extra query predictions")
        records = [
            validate_record(json.loads(path.read_text()), case, experiment_sha256)
            for case, path in zip(cases, wanted)
        ]
        target = args.output_dir / "predictions.jsonl"
        _write_jsonl_atomic(str(target), records)
        summary = {
            "queries": len(records),
            "failed_queries": sum(not row["ok"] for row in records),
            "generated_bundles": sum(row["ok"] for row in records),
            "configurations": sum(len(row.get("results", [])) for row in records),
            "experiment_sha256": experiment_sha256,
            "predictions_sha256": file_hash(target),
        }
        _write_json(str(args.output_dir / "inference_summary.json"), summary)
        print(json.dumps(summary), flush=True)
        return 2 if summary["failed_queries"] else 0
    assigned = [
        (index, case) for index, case in enumerate(cases) if index % args.num_shards == args.shard_index
    ]
    pending, saved = [], {}
    for index, case in assigned:
        path = directory / f"{case['case_id']}.json"
        if path.exists():
            record = validate_record(json.loads(path.read_text()), case, experiment_sha256)
            if record["ok"] or not args.retry_failures:
                saved[case["case_id"]] = record
                continue
        pending.append((index, case))
    if pending:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(42)
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        configure_tokenizer(tokenizer)
        mapping = prepare_atomic_mapping(tokenizer, catalog)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, torch_dtype=torch.bfloat16, device_map=args.device_map, local_files_only=True
        ).eval()
        model.config.use_cache = True
    for index, case in pending:
        started = time.monotonic()
        row = {
            **case,
            "schema_version": VERSION,
            "ok": False,
            "error": None,
            "results": [],
            "experiment_sha256": experiment_sha256,
            "references_used_for_generation": False,
        }
        try:
            bundle = generate_bundle(
                model,
                tokenizer,
                case["query"],
                mapping,
                min_tools=args.min_tools,
                max_tools=args.max_tools,
                max_input_tokens=args.max_input_tokens,
            )
            models = cf[case["query"]]
            results = [
                {
                    "rank": rank,
                    "llm_token": candidate["token"],
                    "tool_tokens": list(bundle["tool_order"]),
                }
                for rank, candidate in enumerate(models, 1)
            ]
            row.update(
                ok=True,
                generated_bundle=bundle,
                tool_tokens=bundle["tool_order"],
                tool_order=bundle["tool_order"],
                tool_count=bundle["tool_count"],
                cf_llm_ranking=models,
                results=results,
            )
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        row["elapsed_seconds"] = time.monotonic() - started
        _write_json(str(directory / f"{case['case_id']}.json"), row)
        saved[case["case_id"]] = row
        print(
            json.dumps(
                {
                    "case_index": index,
                    "total": len(cases),
                    "shard_index": args.shard_index,
                    "ok": row["ok"],
                    "tool_count": row.get("tool_count"),
                    "error": row.get("error"),
                }
            ),
            flush=True,
        )
    failures = sum(saved[case["case_id"]]["ok"] is False for _, case in assigned)
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
