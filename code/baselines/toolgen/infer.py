"""ToolGen atomic retrieval followed by the existing Component-Ret CF pairing."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baselines.baseline1_run_component_retrieve_baseline import (
    _post_json,
    _write_json,
    _write_jsonl_atomic,
    parse_cf_llm_candidates,
)
from training.generator.compact_context import query_key


TURN_END_TOKEN_ID = 128009
NONFUNCTIONAL_CATALOG_IDS = frozenset({"EMPTY"})
MAX_NEW_TOKENS = 2


def functional_catalog(catalog):
    """Exclude the catalog's declared no-tool sentinel from executable retrieval."""
    return [row for row in catalog if row["canonical_id"] not in NONFUNCTIONAL_CATALOG_IDS]


def configure_tokenizer(tokenizer):
    """Use the same Llama 3 turn end as upstream retrieval and training labels."""
    if tokenizer.bos_token != "<|begin_of_text|>":
        raise ValueError("ToolGen retrieval requires the official Llama 3 tokenizer")
    if tokenizer.encode("<|eot_id|>", add_special_tokens=False) != [TURN_END_TOKEN_ID]:
        raise ValueError("The official Llama 3 turn-end token must map to 128009")
    tokenizer.eos_token_id = TURN_END_TOKEN_ID


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cases(path):
    cases = {}
    for row in read_rows(path):
        query = query_key(row["query"])
        if not query:
            raise ValueError("Manifest contains an empty query")
        if query not in cases:
            cases[query] = {
                "case_id": hashlib.sha256(query.encode()).hexdigest(),
                "query": query,
                "dataset_example": row,
                "references": [],
            }
        target = row.get("target")
        if not isinstance(target, str):
            raise ValueError("Evaluation manifest needs an explicit target")
        if target not in cases[query]["references"]:
            cases[query]["references"].append(target)
    if not cases:
        raise ValueError("Evaluation manifest is empty")
    return list(cases.values())


def load_cf_cache(path):
    cached = {}
    for record in read_rows(path):
        if not record.get("ok", True):
            continue
        example = record.get("dataset_example", {})
        query = query_key(record.get("query") or example.get("query"))
        retrieval = record.get("retrieval", {})
        candidates = retrieval.get("parsed_cf_llm_candidates")
        if not candidates:
            candidates = parse_cf_llm_candidates(
                retrieval.get("cf_llm_response", {}),
                limit=10,
            )
        candidates = candidates[:10]
        if not query or not candidates:
            raise ValueError("CF source contains a missing query or model ranking")
        tokens = [candidate["token"] for candidate in candidates]
        if len(tokens) != len(set(tokens)):
            raise ValueError("CF ranking contains duplicate models")
        if query in cached and tokens != [row["token"] for row in cached[query]]:
            raise ValueError("CF source has conflicting rankings for the same query")
        cached[query] = candidates
    return cached


def read_saved_record(path, case, counts, experiment_sha256):
    record = json.loads(path.read_text())
    if any(
        record.get(key) != case[key] for key in ("case_id", "query", "references", "dataset_example")
    ):
        raise ValueError(f"Saved prediction belongs to a different case: {path}")
    if record.get("experiment_sha256", experiment_sha256) != experiment_sha256:
        raise ValueError(f"Saved prediction belongs to a different experiment: {path}")
    if record.get("ok") not in (True, False):
        raise ValueError(f"Saved prediction has no success/failure status: {path}")
    if record["ok"] and set(record.get("by_tool_count", {})) != {str(count) for count in counts}:
        raise ValueError(f"Saved prediction has different tool-count outputs: {path}")
    return record


def merge_predictions(output_dir, cases, counts, experiment_sha256):
    record_dir = output_dir / "per_sample"
    expected_paths = [record_dir / f"{case['case_id']}.json" for case in cases]
    if set(record_dir.glob("*.json")) != set(expected_paths):
        raise ValueError("Per-sample files do not match the complete expected case list")
    records = [
        read_saved_record(path, case, counts, experiment_sha256)
        for path, case in zip(expected_paths, cases)
    ]
    _write_jsonl_atomic(str(output_dir / "predictions.jsonl"), records)
    return records


def prepare_atomic_mapping(tokenizer, catalog):
    """Encode and validate the query-independent catalog once per tokenizer."""
    catalog = functional_catalog(catalog)
    if not catalog:
        raise ValueError("The catalog contains no functional APIs")
    atomic_ids = [tokenizer.encode(row["atomic_token"], add_special_tokens=False) for row in catalog]
    if any(len(ids) != 1 for ids in atomic_ids):
        raise ValueError("Every catalog tool must tokenize to exactly one token")
    by_id = {ids[0]: row for ids, row in zip(atomic_ids, catalog)}
    if len(by_id) != len(catalog) or tokenizer.eos_token_id in by_id:
        raise ValueError("Atomic tools collide with one another or EOS")
    return by_id


def retrieve_tools(model, tokenizer, catalog, query, beam_width, max_input_tokens, atomic_mapping=None):
    import torch
    from baselines.toolgen.train import build_prompt

    if tokenizer.eos_token_id != TURN_END_TOKEN_ID:
        raise ValueError("Configure the ToolGen tokenizer with turn-end ID 128009 before retrieval")
    # Upstream llama-3 trie paths end in <|eot_id|>, not <|end_of_text|>.
    # Keeping this second step preserves its completed-beam score contribution.
    by_id = prepare_atomic_mapping(tokenizer, catalog) if atomic_mapping is None else atomic_mapping
    prompt = build_prompt(tokenizer, query)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    if encoded["input_ids"].shape[1] > max_input_tokens:
        raise ValueError("Query exceeds the frozen input budget")
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    prefix_length = encoded["input_ids"].shape[1]
    allowed_ids = list(by_id)

    def allowed_tokens(batch_id, input_ids):
        if input_ids.shape[0] == prefix_length:
            return allowed_ids
        return [tokenizer.eos_token_id]

    with torch.inference_mode():
        output = model.generate(
            **encoded,
            do_sample=False,
            num_beams=beam_width,
            num_return_sequences=beam_width,
            max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            prefix_allowed_tokens_fn=allowed_tokens,
            renormalize_logits=False,
            length_penalty=1.0,
            return_dict_in_generate=True,
            output_scores=True,
        )
    results = []
    for sequence, score in zip(output.sequences, output.sequences_scores):
        token_id = int(sequence[prefix_length])
        if token_id not in by_id or int(sequence[prefix_length + 1]) != tokenizer.eos_token_id:
            raise ValueError("Generated sequence violates the atomic-tool constraint")
        resource = by_id[token_id]
        results.append(
            {
                "token": resource["output_token"],
                "atomic_token": resource["atomic_token"],
                "score": float(score),
            }
        )
    if len({row["token"] for row in results}) != len(results):
        raise ValueError("ToolGen returned duplicate tools")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    cf_source = parser.add_mutually_exclusive_group()
    cf_source.add_argument("--cf-results", type=Path)
    cf_source.add_argument("--cf-url")
    parser.add_argument(
        "--tool-only", action="store_true", help="Query-only validation of tool selection"
    )
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--tool-counts", default="1,2,3,4,5,6")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--max-input-tokens", type=int, default=8190)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--retry-failures", action="store_true")
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Merge all expected per-sample records without loading a model",
    )
    args = parser.parse_args()

    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("Require num-shards >= 1 and 0 <= shard-index < num-shards")
    if args.split == "test" and args.selection is None:
        parser.error("Test inference requires the frozen validation --selection")
    if args.split == "validation" and args.selection is not None:
        parser.error("Validation sweeps use --tool-counts")
    if args.tool_only and args.split != "validation":
        parser.error("--tool-only is reserved for validation")
    if args.tool_only and (args.cf_results or args.cf_url):
        parser.error("Tool-only validation uses query text without a CF source")
    if not args.tool_only and not (args.cf_results or args.cf_url):
        parser.error("Configuration inference requires --cf-results or --cf-url")
    catalog_path = args.data_dir / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    manifest_path = args.data_dir / f"{args.split}_manifest.jsonl"
    cases = load_cases(manifest_path)
    cache = load_cf_cache(args.cf_results) if args.cf_results else {}
    if args.cf_results and any(case["query"] not in cache for case in cases):
        raise ValueError("CF source does not cover the entire evaluation manifest")
    selection = json.loads(args.selection.read_text()) if args.selection else None
    counts = (
        [int(selection["tool_count"])]
        if selection
        else sorted({int(value) for value in args.tool_counts.split(",")})
    )
    if not counts or min(counts) < 1 or max(counts) > args.beam_width or args.beam_width < 2:
        raise ValueError("Require beam width >= 2 and 1 <= tool counts <= beam width")
    if args.beam_width > len(functional_catalog(catalog)):
        raise ValueError("Beam width exceeds the catalog size")
    training = json.loads((args.model_dir / "training_provenance.json").read_text())
    if training.get("stage") != "retrieval" or training.get("status") != "completed":
        raise ValueError("Inference requires a completed ToolGen retrieval checkpoint")
    if training.get("catalog_sha256") != file_hash(catalog_path):
        raise ValueError("Checkpoint was trained with a different resource catalog")
    if json.loads((args.model_dir / "catalog.json").read_text()) != catalog:
        raise ValueError("Checkpoint resource mapping differs from the prepared catalog")
    model_config = json.loads((args.model_dir / "config.json").read_text())
    context_window = model_config.get("max_position_embeddings")
    if not isinstance(context_window, int) or context_window <= MAX_NEW_TOKENS:
        raise ValueError("Checkpoint must declare its supported context window")
    if not 1 <= args.max_input_tokens <= context_window - MAX_NEW_TOKENS:
        raise ValueError("Input budget plus atomic tool and EOS must fit the checkpoint context window")
    protocol = {
        "catalog_sha256": file_hash(catalog_path),
        "preparation_sha256": file_hash(args.data_dir / "preparation.json"),
        "model_dir": str(args.model_dir.resolve()),
        "model_config_sha256": file_hash(args.model_dir / "config.json"),
        "training_provenance_sha256": file_hash(args.model_dir / "training_provenance.json"),
        "inference_code_sha256": file_hash(Path(__file__)),
        "beam_width": args.beam_width,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": MAX_NEW_TOKENS,
        "model_context_window": context_window,
        "input_policy": "complete_prompt_without_truncation_within_model_context",
        "cf_topk": 10,
        "pairing": "one_tool_set_with_cf_models_in_original_order",
        "retrieval": "atomic_token_then_eos_constrained_beam",
        "turn_end_token_id": TURN_END_TOKEN_ID,
        "functional_resource_count": len(functional_catalog(catalog)),
        "excluded_nonfunctional_ids": sorted(
            row["canonical_id"] for row in catalog if row["canonical_id"] in NONFUNCTIONAL_CATALOG_IDS
        ),
    }
    if selection and selection["protocol"] != protocol:
        raise ValueError("Test protocol differs from the frozen validation protocol")
    metadata = {
        "split": args.split,
        "tool_only": args.tool_only,
        "protocol": protocol,
        "tool_counts": counts,
        "num_cases": len(cases),
        "expected_case_ids": [case["case_id"] for case in cases],
        "cases_manifest_sha256": file_hash(manifest_path),
        "cf_results_sha256": file_hash(args.cf_results) if args.cf_results else None,
        "cf_url": args.cf_url,
        "selection_sha256": file_hash(args.selection) if args.selection else None,
    }
    if args.check_inputs:
        print(json.dumps(metadata, indent=2))
        return
    experiment_sha256 = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output_dir / "experiment_metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError("Output directory belongs to a different run")
    _write_json(str(metadata_path), metadata)
    record_dir = args.output_dir / "per_sample"
    record_dir.mkdir(exist_ok=True)
    if args.merge_only:
        records = merge_predictions(args.output_dir, cases, counts, experiment_sha256)
        failures = sum(record["ok"] is False for record in records)
        print(json.dumps({"merged_cases": len(records), "failed_cases": failures}), flush=True)
        if failures:
            raise SystemExit(2)
        return

    assigned = [
        (index, case) for index, case in enumerate(cases) if index % args.num_shards == args.shard_index
    ]
    records_by_id = {}
    pending = []
    for index, case in assigned:
        destination = record_dir / f"{case['case_id']}.json"
        if destination.exists():
            saved = read_saved_record(destination, case, counts, experiment_sha256)
            if saved.get("ok") or not args.retry_failures:
                records_by_id[case["case_id"]] = saved
                continue
        pending.append((index, case))
    if pending:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        configure_tokenizer(tokenizer)
        atomic_mapping = prepare_atomic_mapping(tokenizer, catalog)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir,
            torch_dtype=torch.bfloat16,
            device_map=args.device_map,
            local_files_only=True,
        ).eval()
        model.config.use_cache = True
    for index, case in pending:
        destination = record_dir / f"{case['case_id']}.json"
        started = time.monotonic()
        record = {**case, "ok": False, "by_tool_count": {}, "experiment_sha256": experiment_sha256}
        try:
            if args.tool_only:
                llms = []
            elif args.cf_url:
                payload = {
                    "query": case["query"],
                    "top_k": 10,
                    "topk": 10,
                    "rewrite": False,
                    "agg": "max",
                    "include_raw_agent": False,
                }
                response = _post_json(args.cf_url, payload, timeout=120)
                llms = parse_cf_llm_candidates(response, limit=10)
            else:
                llms = cache[case["query"]]
            if not args.tool_only and (not llms or len({row["token"] for row in llms}) != len(llms)):
                raise ValueError("CF returned an empty or duplicate model ranking")
            tools = retrieve_tools(
                model,
                tokenizer,
                catalog,
                case["query"],
                args.beam_width,
                args.max_input_tokens,
                atomic_mapping=atomic_mapping,
            )
            for count in counts:
                selected = [row["token"] for row in tools[:count]]
                configurations = [
                    {"rank": rank, "llm_token": llm["token"], "tool_tokens": selected}
                    for rank, llm in enumerate(llms[:10], 1)
                ]
                record["by_tool_count"][str(count)] = {
                    "results": configurations,
                    "tool_tokens": selected,
                }
            record.update(ok=True, tool_ranking=tools, cf_llm_ranking=llms)
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
        record["elapsed_seconds"] = time.monotonic() - started
        _write_json(str(destination), record)
        records_by_id[case["case_id"]] = record
        print(
            json.dumps(
                {
                    "case_index": index,
                    "total": len(cases),
                    "shard_index": args.shard_index,
                    "ok": record["ok"],
                }
            ),
            flush=True,
        )
    records = [records_by_id[case["case_id"]] for _, case in assigned]
    if args.num_shards == 1:
        _write_jsonl_atomic(str(args.output_dir / "predictions.jsonl"), records)
    else:
        diagnostic = args.output_dir / "shards" / f"{args.shard_index:03d}_of_{args.num_shards:03d}.json"
        _write_json(
            str(diagnostic),
            {
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "experiment_sha256": experiment_sha256,
                "case_ids": [record["case_id"] for record in records],
                "failed_cases": sum(record["ok"] is False for record in records),
            },
        )
    if any(record["ok"] is False for record in records):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
