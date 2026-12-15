#!/usr/bin/env python3
"""Run one Table 2 RAG method on frozen retrieval inputs, with resumable results."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
from itertools import islice
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit


GPT_MODELS = (
    "gpt-5.6-luna",
    "gpt-5.6-terra",
    "gpt-5.6-sol",
    "gpt-5.4-2026-03-05",
    "gpt-5.4-mini-2026-03-17",
    "gpt-5.4-nano-2026-03-17",
)
SILICONFLOW_MODELS = ("deepseek-ai/DeepSeek-V4-Pro", "Qwen/Qwen3.8-27B", "Pro/moonshotai/Kimi-K2.6")


def configure_imports(project):
    project = project.resolve()
    os.environ["AGENTCOMPOSITION_ROOT"] = str(project)
    sys.path[:0] = [str(project / "baselines"), str(project)]


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_evidence(source):
    """Validate the historical baseline4 input shape without requiring a Top1 run."""
    manifest = read_jsonl(source / "sample_manifest.jsonl")
    by_id = {}
    for row in read_jsonl(source / "results.jsonl"):
        sid = row["dataset_example"]["sample_id"]
        if sid in by_id or not row.get("ok", True):
            raise ValueError(f"Duplicate or incomplete retrieval evidence: {sid}")
        if not row["query"] or not row["context"]["text"] or not row["config"]["model_dir"]:
            raise ValueError(f"Missing query, retrieval context, or tokenizer: {sid}")
        by_id[sid] = row
    ids = [sample["sample_id"] for sample in manifest]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or set(ids) != set(by_id)
        or any(
            not isinstance(s, str) or not re.fullmatch(r"[\w.-]+", s) or s in {".", ".."} for s in ids
        )
    ):
        raise ValueError("Retrieval evidence and manifest must contain the same unique sample IDs")
    rows = [by_id[sid] for sid in ids]
    if any(row["dataset_example"] != sample for row, sample in zip(rows, manifest)):
        raise ValueError("Retrieval evidence does not match the frozen manifest")
    if len({row["config"]["model_dir"] for row in rows}) != 1:
        raise ValueError("All queries must use the same prompt tokenizer")
    return manifest, rows


def write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def configure_provider(args, b5):
    if args.model == "llama":
        return "local"
    siliconflow = args.model in SILICONFLOW_MODELS
    if siliconflow:
        from baseline_siliconflow_top10 import siliconflow_payload

        b5.build_payload = siliconflow_payload
        os.environ["OPENAI_API_KEY"] = os.environ.get("SILICONFLOW_API_KEY", "")
        args.api_base_url = args.api_base_url or os.environ.get(
            "SILICONFLOW_BASE_URL", "http://127.0.0.1:18082/v1"
        )
        args.api_mode = "chat_completions"
    else:
        args.api_base_url = args.api_base_url or os.environ.get(
            "OPENAI_BASE_URL", "http://127.0.0.1:18080/v1"
        )
        args.api_mode = args.api_mode or "responses"
    endpoint = urlsplit(args.api_base_url)
    if (
        endpoint.scheme not in {"http", "https"}
        or not endpoint.hostname
        or endpoint.username is not None
        or endpoint.query
        or endpoint.fragment
    ):
        raise ValueError("Pass the gateway URL without embedded credentials, query, or fragment")
    return "siliconflow" if siliconflow else "openai"


def request_more(messages, results):
    sent = [dict(message) for message in messages]
    excluded = "\n".join(r["strict_text"] for r in results)
    sent[-1]["content"] += (
        f"\nADDITIONAL CANDIDATES REQUIRED\nReturn exactly {10 - len(results)} further distinct "
        "configurations, in descending suitability. Do not repeat any configuration below. "
        "Tool reordering is a duplicate.\n" + excluded
    )
    return sent


def local_generate(model, tokenizer, messages, torch, max_new_tokens):
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    n_input = encoded["input_ids"].shape[1]
    capacity = min(max_new_tokens, model.config.max_position_embeddings - n_input)
    if capacity < 256:
        raise ValueError("Repair input exhausts the Llama context window")
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=capacity,
            do_sample=False,
            num_beams=1,
            num_return_sequences=1,
            pad_token_id=tokenizer.pad_token_id,
        )
    text = tokenizer.decode(generated[0, n_input:], skip_special_tokens=True)
    return text, {"input_tokens": n_input, "output_tokens": generated.shape[1] - n_input}


def recover_bare_llm(attempts, parser):
    """Replay the archived SiliconFlow wrapper-only recovery after an empty list."""
    results = []
    for attempt in attempts:
        text = re.sub(
            r"(?m)^(\s*)(LLM_[^<>\n]+?)(\s+)(?=<+TOOL_SEP>)",
            lambda m: m[1] + "<" + m[2].strip() + ">" + m[3],
            attempt["raw_output"],
        )
        results, _ = parser(text, results)
        if len(results) == 10:
            return results
    return []


def run(args, b5, common, torch, tokenizer_class):
    manifest, rows = load_evidence(args.source_experiment)
    indexes = list(range(args.start_index + args.shard_index, len(rows), args.shards))
    if args.limit:
        indexes = indexes[: args.limit]
    if not indexes:
        raise ValueError("No queries selected")
    b4, sota = common.modules()
    model_dir = rows[0]["config"]["model_dir"]
    weights_dir = args.llama_model_dir or Path(model_dir)
    tokenizer = tokenizer_class.from_pretrained(model_dir, local_files_only=True)
    prepared = {}
    for index in indexes:
        row = rows[index]
        prepared[index] = common.prompt(
            {"query": row["query"], "context": row["context"]}, b4, sota, tokenizer
        )
    provider = configure_provider(args, b5)
    if args.dry_run:
        print(
            json.dumps({"source_queries": len(manifest), "prepared": len(indexes), "provider": provider})
        )
        return
    out = args.output_dir
    config = {
        "protocol": "ranked_list_top10_v1",
        "provider": provider,
        "model": args.model,
        "seed": 42,
        "input_budget": 6000,
        "max_new_tokens": args.max_new_tokens,
        "max_repairs": 2,
        "api_mode": args.api_mode if provider != "local" else None,
        "api_base_url": args.api_base_url if provider != "local" else None,
        "source_sha256": b5.file_digest(args.source_experiment / "results.jsonl"),
        "manifest_sha256": b5.file_digest(args.source_experiment / "sample_manifest.jsonl"),
        "messages_sha256": [prepared[i][3]["messages_sha256"] for i in indexes],
        "code_sha256": {
            Path(p).name: b5.file_digest(p)
            for p in (__file__, common.__file__, b5.__file__, b4.__file__, sota.__file__)
        },
    }
    if provider == "local":
        config["llama_model_dir"] = str(weights_dir.resolve())
        weights_manifest = weights_dir / "files.tsv"
        if weights_manifest.is_file():
            config["llama_model_manifest_sha256"] = b5.file_digest(weights_manifest)
    if args.start_index:
        config["start_index"] = args.start_index
    config_path = out / "config.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        if saved != config:
            runner = Path(__file__).name
            expected = {
                **config,
                "code_sha256": {**config["code_sha256"], runner: args.previous_scheduler_sha},
            }
            if not args.previous_scheduler_sha or saved != expected:
                raise ValueError("Resume requires the same source, protocol, endpoint and model")
            config = saved
    fingerprint = b5.digest(config)
    b5.write_json(config_path, config)
    b5.write_json(
        out / "execution_schedule.json",
        {
            "policy": "bounded rolling window",
            "workers": args.workers,
            "runner_sha256": b5.file_digest(__file__),
            "prediction_config_sha256": fingerprint,
        },
    )
    model = None
    if provider == "local":
        tokenizer, model, _ = b4._load_base_model(
            str(weights_dir), torch_dtype="bfloat16", device_map="auto"
        )

    def one(index):
        sample = manifest[index]
        sid = sample["sample_id"]
        path = out / "per_sample" / f"{sid}.json"
        messages, llms, tools, audit = prepared[index]
        record = {
            "dataset_example": {key: sample[key] for key in ("sample_id", "qid")},
            "baseline": "RAG-Llama" if provider == "local" else b5.baseline_name(args.model),
            "config_sha256": fingerprint,
            "results": [],
            "attempts": [],
            "prompt": {"messages": messages, **audit},
            "complete": False,
        }
        if path.exists():
            record = json.loads(path.read_text())
            if record["config_sha256"] != fingerprint or record["dataset_example"]["sample_id"] != sid:
                raise ValueError("Cached result has different provenance")
            if record["complete"]:
                return record
        results = record["results"]
        attempts = record["attempts"]

        def parse(text, previous):
            return common.parse_candidates(text, llms, tools, b4, sota, previous)

        while len(results) < 10 and len(attempts) < 3:
            sent = request_more(messages, results) if attempts else messages
            if model is None:
                text, api = b5.call_api(args, sent)
            else:
                text, api = local_generate(model, tokenizer, sent, torch, args.max_new_tokens)
            refused = bool(api.get("refusals"))
            results, rejected = parse(text, results) if not refused else (results, {})
            attempts.append(
                {
                    "raw_output": text,
                    "api": api,
                    "rejected": rejected,
                    "messages_sha256": b5.digest(sent),
                }
            )
            record["results"] = results
            if refused:
                record["status"] = "provider_refusal"
                break
            b5.write_json(path, record)
        if not results and provider == "siliconflow" and not record.get("status"):
            results = recover_bare_llm(attempts, parse)
            if results:
                record["posthoc_parser_normalization"] = (
                    "wrap bare line-start LLM identifier before TOOL_SEP"
                )
        record.update(results=results, ok=bool(results), complete=True)
        record.setdefault("status", "complete" if results else "no_parseable_candidates")
        b5.write_json(path, record)
        print(
            f"[{args.model}] {sid} candidates={len(results)} saved_responses={len(attempts)}", flush=True
        )
        return record

    by_index = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        remaining = iter(indexes)
        active = {executor.submit(one, i): i for i in islice(remaining, args.workers)}
        while active:
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                by_index[active.pop(future)] = future.result()
            for index in islice(remaining, len(finished)):
                active[executor.submit(one, index)] = index
    records = [by_index[index] for index in indexes]
    write_jsonl(out / "results.jsonl", records)
    b5.write_json(
        out / "completed.json",
        {
            "queries": len(records),
            "expected_source_queries": len(rows),
            "empty_lists": sum(not r["ok"] for r in records),
            "config_sha256": fingerprint,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("llama", *GPT_MODELS, *SILICONFLOW_MODELS), required=True)
    parser.add_argument("--source-experiment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--llama-model-dir",
        type=Path,
        help="Weights directory when the frozen prompt tokenizer is separate",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--start-index", type=int, default=0, help="Skip a completed prefix before sharding"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--api-base-url", default="")
    parser.add_argument("--api-mode", choices=("responses", "chat_completions"))
    parser.add_argument("--api-timeout", type=float, default=300)
    parser.add_argument("--api-retries", type=int, default=2)
    parser.add_argument(
        "--previous-scheduler-sha",
        help="Verify a prior runner hash when resuming a scheduling-only change",
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.http_proxy = ""
    if (
        args.workers < 1
        or args.shards < 1
        or not 0 <= args.shard_index < args.shards
        or args.start_index < 0
        or args.limit < 0
    ):
        parser.error("Invalid worker, shard or limit settings")
    if args.model == "llama" and args.workers != 1:
        parser.error("Use distinct GPU shards for parallel Llama decoding")
    if args.llama_model_dir and args.model != "llama":
        parser.error("--llama-model-dir requires --model llama")
    configure_imports(args.project_root)
    import baseline5_run_infer_rag_gpt as b5

    b5.ensure_env_cuda_library()
    import baseline_top10_common as common
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(4)
    torch.manual_seed(42)
    if args.dry_run:
        run(args, b5, common, torch, AutoTokenizer)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, b5, common, torch, AutoTokenizer)


if __name__ == "__main__":
    main()
