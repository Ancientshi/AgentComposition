#!/usr/bin/env python3
"""Run AnyTool-Retriever and pair its final tool subset with frozen CF models."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.anytool.client import ChatClient, write_json
from baselines.anytool.retriever import AnyToolRetriever
from baselines.anytool.upstream import file_sha256, load_upstream
from baselines.toolgen.infer import load_cases, load_cf_cache
from baselines.baseline1_run_component_retrieve_baseline import _write_jsonl_atomic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hierarchy", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cf-results", type=Path)
    parser.add_argument("--upstream-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--api-base-url", required=True)
    parser.add_argument(
        "--api-provenance-url", help="Actual provider URL when api-base-url is a local relay"
    )
    parser.add_argument("--model", default="gpt-5.6-terra")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-completion-tokens", type=int, default=4096)
    parser.add_argument("--api-timeout", type=int, default=180)
    parser.add_argument("--api-retries", type=int, default=5)
    parser.add_argument("--api-concurrency", type=int, default=8)
    parser.add_argument("--query-workers", type=int, default=4)
    parser.add_argument("--agent-workers", type=int, default=16)
    parser.add_argument("--max-calls", type=int, default=200)
    parser.add_argument("--max-agents", type=int, default=128)
    parser.add_argument("--leaf-tool-number", type=int, default=5)
    parser.add_argument("--pool-size", type=int, default=64)
    parser.add_argument("--max-tools", type=int, default=6)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Format-only run on a separate training query, without CF pairing or metric selection",
    )
    parser.add_argument("--retry-failures", action="store_true")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    positive = (
        args.max_completion_tokens,
        args.api_timeout,
        args.api_retries,
        args.api_concurrency,
        args.query_workers,
        args.agent_workers,
        args.max_agents,
        args.leaf_tool_number,
        args.pool_size,
        args.max_tools,
    )
    if min(positive) < 1 or args.max_calls < 4 or not 0 <= args.temperature <= 2:
        parser.error("Budgets must be positive, max-calls >= 4, and 0 <= temperature <= 2")
    if not args.pilot and args.cf_results is None:
        parser.error("Evaluation requires the original frozen --cf-results")
    hierarchy = json.loads(args.hierarchy.read_text(encoding="utf-8"))
    prompts, functions, upstream = load_upstream(args.upstream_dir, args.leaf_tool_number)
    cases = load_cases(args.manifest)
    cf_cache = load_cf_cache(args.cf_results) if args.cf_results else {}
    if not args.pilot and any(case["query"] not in cf_cache for case in cases):
        raise ValueError("Frozen CF cache does not cover every evaluation query")
    settings = {
        "leaf_tool_number": args.leaf_tool_number,
        "max_api_number": args.pool_size,
        "max_selected_apis": args.max_tools,
        "max_agent_steps": 20,
        "max_agents": args.max_agents,
        "max_calls": args.max_calls,
        "max_total_tokens": 200000,
        "agent_workers": args.agent_workers,
    }
    protocol = {
        "method": "AnyTool-Retriever",
        "hierarchy_sha256": file_sha256(args.hierarchy),
        "upstream": upstream,
        "search_settings": settings,
        "controller_model": args.model,
        "api_base_url": args.api_provenance_url or args.api_base_url,
        "api_transport_url": args.api_base_url,
        "temperature": args.temperature,
        "seed": 123,
        "max_completion_tokens": args.max_completion_tokens,
        "api_timeout": args.api_timeout,
        "api_retries": args.api_retries,
        "api_concurrency": args.api_concurrency,
        "query_workers": args.query_workers,
        "function_transport": "OpenAI-compatible chat/completions tools",
        "pairing": "Same final API subset paired with original frozen CF model ranking",
        "tool_count_semantics": "Upper bound on final subset size; actual size may be zero to the bound",
        "pool_policy": "Native unranked API pool followed by one task-conditioned LLM subset selection",
        "feedback": "Catalog-description solvability only; executor feedback and self-reflection disabled",
        "final_subset_budget": "Up to three calls reserved within max_calls; subset calls are outside the native 200k search-token stopping rule",
        "adaptations": [
            "Controller, description-only judge and final subset use the explicitly requested model instead of upstream GPT-4",
            "Temperature is explicit; upstream left the temperature unset",
            "API catalog hierarchy and category descriptions are supplied by the catalog-only preparation",
            "One final subset-selection step adapts the candidate pool to the six-component recommendation budget",
        ],
        "code_sha256": {
            name: file_sha256(Path(__file__).parent / name)
            for name in ("infer.py", "retriever.py", "client.py", "upstream.py")
        },
    }
    metadata = {
        "method": "AnyTool-Retriever",
        "split": "validation" if args.pilot else "test",
        "pilot": args.pilot,
        "tool_only": args.pilot,
        "protocol": protocol,
        "tool_counts": [args.max_tools],
        "num_cases": len(cases),
        "expected_case_ids": [case["case_id"] for case in cases],
        "cases_manifest_sha256": file_sha256(args.manifest),
        "cf_results_sha256": file_sha256(args.cf_results) if args.cf_results else None,
    }
    if args.check_inputs:
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return
    metadata_path = args.output_dir / "experiment_metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text(encoding="utf-8")) != metadata:
        raise ValueError("Output directory belongs to a different experiment")
    write_json(metadata_path, metadata)
    experiment_sha256 = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    client = ChatClient(
        args.api_base_url,
        args.model,
        args.api_key_env,
        args.api_timeout,
        args.api_retries,
        args.api_concurrency,
        args.temperature,
        args.max_completion_tokens,
    )
    retriever = AnyToolRetriever(hierarchy, prompts, functions, client, **settings)

    def run_case(case):
        destination = args.output_dir / "per_sample" / f"{case['case_id']}.json"
        if destination.exists():
            saved = json.loads(destination.read_text(encoding="utf-8"))
            if saved.get("experiment_sha256") != experiment_sha256 or any(
                saved.get(key) != case[key] for key in case
            ):
                raise ValueError(
                    "Saved prediction differs from the frozen query, references or protocol"
                )
            if saved.get("ok") or not args.retry_failures:
                return saved
        record = {
            **case,
            "method": "AnyTool-Retriever",
            "experiment_sha256": experiment_sha256,
            "ok": False,
            "by_tool_count": {str(args.max_tools): {"results": [], "tool_tokens": []}},
        }
        started = time.monotonic()
        try:
            retrieval = retriever.retrieve(case["query"], args.output_dir / "traces" / case["case_id"])
            selected = retrieval["selected_tool_tokens"]
            llms = cf_cache.get(case["query"], [])
            predictions = [
                {"rank": rank, "llm_token": llm["token"], "tool_tokens": selected}
                for rank, llm in enumerate(llms[:10], 1)
            ]
            record["by_tool_count"][str(args.max_tools)] = {
                "results": predictions,
                "tool_tokens": selected,
            }
            record.update(
                ok=True,
                results=predictions,
                retrieval=retrieval,
                actual_tool_count=len(selected),
                cf_llm_ranking=llms,
            )
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
            trace_path = args.output_dir / "traces" / case["case_id"] / "retrieval.json"
            if trace_path.exists():
                record["retrieval"] = json.loads(trace_path.read_text(encoding="utf-8"))
        record["elapsed_seconds"] = time.monotonic() - started
        write_json(destination, record)
        return record

    records = {}
    with ThreadPoolExecutor(max_workers=args.query_workers) as executor:
        futures = {executor.submit(run_case, case): case for case in cases}
        for future in as_completed(futures):
            record = future.result()
            records[record["case_id"]] = record
            print(
                json.dumps(
                    {
                        "completed": len(records),
                        "total": len(cases),
                        "case_id": record["case_id"],
                        "ok": record["ok"],
                    }
                ),
                flush=True,
            )
    ordered = [records[case["case_id"]] for case in cases]
    _write_jsonl_atomic(str(args.output_dir / "predictions.jsonl"), ordered)
    if any(record["ok"] is False for record in ordered):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
