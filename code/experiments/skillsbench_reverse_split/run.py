"""Prepare and score the SkillsBench 19/78 split (Table 3)."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from urllib import error, request


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from evaluation.metrics_core import evaluate, skills_candidates


MODELS = {
    "GPT-5.4": "gpt-5.4-2026-03-05",
    "GPT-5.4-mini": "gpt-5.4-mini-2026-03-17",
    "GPT-5.4-nano": "gpt-5.4-nano-2026-03-17",
    "GPT-5.6-Luna": "gpt-5.6-luna",
    "GPT-5.6-Terra": "gpt-5.6-terra",
    "GPT-5.6-Sol": "gpt-5.6-sol",
    "DeepSeek-V4-Pro": "deepseek-ai/DeepSeek-V4-Pro",
    "Qwen3.8-27B": "Qwen/Qwen3.8-27B",
    "Kimi-K2.6": "Pro/moonshotai/Kimi-K2.6",
}
METRICS = [
    "ToolR@1",
    "Tool-Hit@10",
    "CompR@1",
    "CR-Hit@1",
    "CR-Hit@10",
    "CR-MRR@10",
    "RDCR@10",
    "RDCP@10",
]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def output_file(root, model, sid):
    return root / model / "per_sample" / f"{sid}.json"


def valid_response(row, model, sid, messages):
    return (
        row.get("sample_id") == sid
        and row.get("messages") == messages
        and row.get("api", {}).get("returned_model") == model
        and isinstance(row.get("raw_output"), str)
        and isinstance(row.get("results"), list)
        and not row.get("transport_error")
        and not row.get("generation_error")
    )


def prepare(source, out):
    split_path = source / "dataset/SkillBench_SFT_v1/split_manifest.json"
    dataset = source / "dataset/SkillBench"
    split = read(split_path)["query_ids"]
    train_ids, test_ids = sorted(split["val"] + split["test"]), sorted(split["train"])
    questions = read(dataset / "canonical/questions/merge.json")
    labels = read(dataset / "canonical/rankings/merge.json")["rankings"]
    agents = read(dataset / "agents/merge.json")
    assert len(train_ids) == len(set(train_ids)) == 19
    assert len(test_ids) == len(set(test_ids)) == 78
    assert set(train_ids).isdisjoint(test_ids) and set(train_ids + test_ids) == set(questions)

    def records(ids, origin):
        return [
            {
                "sample_id": sid,
                "task_id": questions[sid]["metadata"]["task_id"],
                "query": questions[sid]["input"],
                "original_split": origin(sid),
            }
            for sid in ids
        ]

    train = records(train_ids, lambda sid: "val" if sid in split["val"] else "test")
    test = records(test_ids, lambda _: "train")
    train_tasks = {row["task_id"] for row in train}
    test_tasks = {row["task_id"] for row in test}
    assert len(train_tasks) == 16 and len(test_tasks) == 63 and train_tasks.isdisjoint(test_tasks)
    train_queries = {" ".join(row["query"].casefold().split()) for row in train}
    test_queries = {" ".join(row["query"].casefold().split()) for row in test}
    assert (
        len(train_queries) == 19 and len(test_queries) == 78 and train_queries.isdisjoint(test_queries)
    )

    def references(ids):
        return {
            sid: [
                {"llm": agents[aid]["M"].get("name"), "tools": agents[aid]["T"]["tools"]}
                for aid in labels[sid]
            ]
            for sid in ids
        }

    train_gold, test_gold = references(train_ids), references(test_ids)
    assert sum(len(refs) for refs in train_gold.values()) == 110
    assert sum(bool(g["llm"]) for refs in train_gold.values() for g in refs) == 109
    assert sum(len(refs) for refs in test_gold.values()) == 506
    assert all(g["llm"] for refs in test_gold.values() for g in refs)
    catalog_path = source / "EXP/SkillsBench_TEST19_20260923/catalog_map.json"
    catalog = read(catalog_path)
    assert len(catalog["llms"]) == 19 and len(catalog["components"]) == 175
    frozen = source / "EXP/SkillBench_FROZEN_97"
    sources = [
        source / "EXP" / name
        for name in [
            "SkillBench_EXTRA_12",
            "SkillBench_SFT_v1_NO_CRITIC",
            "SkillBench_FROZEN_97",
            "SkillsBench_TEST19_20260923",
        ]
    ]
    messages, prompt_provenance = {}, {}
    for row in test:
        sid = row["sample_id"]
        path = output_file(frozen, MODELS["GPT-5.4"], sid)
        canonical = read(path)
        assert canonical["sample_id"] == sid and canonical["api"]["returned_model"] == MODELS["GPT-5.4"]
        messages[sid] = canonical["messages"]
        assert [msg["role"] for msg in messages[sid]] == ["system", "user"]
        assert messages[sid][1]["content"].endswith("\n\nUser query:\n" + row["query"])
        prompt_provenance[sid] = {"path": str(path), "sha256": sha(path)}

    protocol = {
        "split": "reverse_original_task_split",
        "train_tasks": sorted(train_tasks),
        "test_tasks": sorted(test_tasks),
        "train_ids": train_ids,
        "test_ids": test_ids,
        "train_resolved_pairs": 109,
        "train_tool_only_pairs": 1,
        "test_resolved_pairs": 506,
        "models": MODELS,
        "source_split_sha256": sha(split_path),
        "source_catalog_sha256": sha(catalog_path),
        "baselines_only": True,
        "prompt_policy": "Exact original frozen97 first-response system and user messages. Gold is evaluated locally.",
        "generation_policy": "One semantic response per model and query, at most three transport attempts. No format repair.",
        "evaluation_policy": "Original all19 literal identifier and fixed-10 missing-slot scoring, query-macro over all78.",
    }
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and read(protocol_path) != protocol:
        raise ValueError("Output already contains a different protocol")
    write(protocol_path, protocol)
    for filename, value in [
        ("train_manifest.json", train),
        ("test_manifest.json", test),
        ("train_gold.json", train_gold),
        ("gold.json", test_gold),
        ("catalog_map.json", catalog),
        ("messages.json", messages),
        ("prompt_provenance.json", prompt_provenance),
    ]:
        write(out / filename, value)

    cached, missing = {}, []
    for model in MODELS.values():
        for sid in test_ids:
            dest = output_file(out, model, sid)
            if dest.exists():
                if not valid_response(read(dest), model, sid, messages[sid]):
                    raise ValueError(f"Incompatible existing response for {model}/{sid}")
                continue
            for base in sources:
                path = output_file(base, model, sid)
                if path.exists():
                    row = read(path)
                    if valid_response(row, model, sid, messages[sid]):
                        write(dest, row)
                        cached[f"{model}/{sid}"] = {"path": str(path), "sha256": sha(path)}
                        break
            else:
                missing.append({"model": model, "sample_id": sid})
    cache_path = out / "cached_prediction_provenance.json"
    previous = read(cache_path) if cache_path.exists() else {}
    write(cache_path, {**previous, **cached})
    write(out / "missing_api_requests.json", missing)
    print(
        json.dumps(
            {
                "train_tasks": 16,
                "train_queries": 19,
                "test_tasks": 63,
                "test_queries": 78,
                "cache_copies": len(cached),
                "missing_requests": len(missing),
            }
        )
    )


def execute(out, provider, workers):
    messages = read(out / "messages.json")
    tasks = [
        t
        for t in read(out / "missing_api_requests.json")
        if t["model"].startswith("gpt-") == (provider == "GPT")
    ]
    url = (
        os.environ.get(
            provider + "_BASE_URL",
            "http://127.0.0.1:" + ("18080" if provider == "GPT" else "18082") + "/v1",
        ).rstrip("/")
        + "/chat/completions"
    )
    key = os.environ.get(provider + "_API_KEY")

    def call(task):
        model, sid = task["model"], task["sample_id"]
        path = output_file(out, model, sid)
        if path.exists():
            if not valid_response(read(path), model, sid, messages[sid]):
                raise ValueError("Incompatible existing response")
            return
        payload = {"model": model, "messages": messages[sid], "temperature": 0, "stream": False, "n": 1}
        payload.update(
            {"max_completion_tokens": 5000, "reasoning_effort": "none", "store": False}
            if provider == "GPT"
            else {"max_tokens": 5000, "enable_thinking": False}
        )
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = "Bearer " + key
        req = request.Request(url, json.dumps(payload).encode(), headers=headers)
        opener = request.build_opener(request.ProxyHandler({}))
        start = time.monotonic()
        for attempt in range(3):
            try:
                with opener.open(req, timeout=300) as response:
                    body = json.load(response)
                break
            except error.HTTPError as exc:
                if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                    raise RuntimeError(f"HTTP {exc.code}") from None
            except (error.URLError, TimeoutError, ConnectionError):
                if attempt == 2:
                    raise RuntimeError("API connection failed after three transport attempts") from None
            time.sleep(2**attempt)
        choices = body.get("choices")
        if body.get("model") != model or not isinstance(choices, list) or len(choices) != 1:
            raise RuntimeError("Returned model identity or response schema mismatch")
        text = choices[0]["message"].get("content") or ""
        row = {
            "sample_id": sid,
            "raw_output": text,
            "messages": messages[sid],
            "results": [],
            "elapsed_sec": time.monotonic() - start,
            "api": {
                "requested_model": model,
                "returned_model": body["model"],
                "usage": body.get("usage"),
                "finish_reason": choices[0].get("finish_reason"),
                "response_id": body.get("id"),
            },
        }
        try:
            ranking = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip()))["ranking"]
            if not isinstance(ranking, list):
                raise ValueError("ranking is not a list")
            row["results"] = ranking[:10]
        except (KeyError, TypeError, ValueError) as exc:
            row["format_error"] = type(exc).__name__
        write(path, row)

    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(call, t): t for t in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            try:
                future.result()
            except (RuntimeError, KeyError, TypeError, ValueError) as exc:
                errors.append({**task, "error": str(exc)})
            print(i, len(tasks), task["model"], task["sample_id"], "errors", len(errors), flush=True)
    write(out / f"{provider.lower()}_api_status.json", {"expected": len(tasks), "errors": errors})
    if errors:
        raise SystemExit(1)


def score(out, ours=None, destination=None):
    protocol = read(out / "protocol.json")
    ids = protocol["test_ids"]
    gold, catalog, messages = (
        read(out / name) for name in ("gold.json", "catalog_map.json", "messages.json")
    )
    assert len(ids) == len(set(ids)) == 78 and set(ids) == set(gold) == set(messages)
    destination = destination or out
    destination.mkdir(parents=True, exist_ok=True)
    scores, per_query, incomplete = {}, [], {}
    methods = dict(MODELS)
    if ours:
        methods["Ours"] = "ours"
        ours_protocol = read(ours / "inference_protocol.json")
        assert ours_protocol["reverse_test_manifest_sha256"] == sha(out / "test_manifest.json")
    for method, model in methods.items():
        rows = []
        for sid in ids:
            is_ours = method == "Ours"
            path = ours / "per_sample" / f"{sid}.json" if is_ours else output_file(out, model, sid)
            if not path.exists():
                continue
            row = read(path)
            if is_ours:
                assert (
                    row["sample_id"] == sid
                    and row["checkpoint_sha256"] == ours_protocol["checkpoint_sha256"]
                )
                assert not row.get("generation_error")
            elif not valid_response(row, model, sid, messages[sid]):
                continue
            candidates = skills_candidates(row, catalog["components"], catalog["llms"])
            metrics = evaluate(candidates, gold[sid])
            rows.append({"method": method, "sample_id": sid, **{k: metrics[k] for k in METRICS}})
        if len(rows) != len(ids):
            incomplete[method] = len(rows)
            continue
        scores[method] = {k: 100 * statistics.fmean(row[k] for row in rows) for k in METRICS}
        per_query.extend(rows)
    write(
        destination / "metrics.json",
        {"n_queries": len(ids), "methods": scores, "incomplete": incomplete},
    )
    write(destination / "per_query_metrics.json", per_query)
    with (destination / "results_percent.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Method", "N", *METRICS])
        writer.writeheader()
        writer.writerows(
            {"Method": method, "N": len(ids), **values} for method, values in scores.items()
        )
    print(json.dumps({"complete_methods": scores, "incomplete_counts": incomplete}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "api", "score"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--ours", type=Path)
    parser.add_argument("--score-dir", type=Path)
    parser.add_argument("--provider", choices=("GPT", "SILICONFLOW"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.action == "prepare":
        if args.source is None:
            parser.error("--source is required for prepare")
        prepare(args.source, args.out)
    elif args.action == "api":
        if args.provider is None:
            parser.error("--provider is required for api")
        execute(args.out, args.provider, args.workers)
    else:
        score(args.out, args.ours, args.score_dir)
