"""Run the continued V10 generator with component beam search and no critic."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import types

LOCAL_SCORER_SHA = "fad59e9e0e6fa42cf373b2dff1e9cf166507bf5ca0fad53afcc6335e88539413"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def serialized(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(serialized(value).encode()).hexdigest()


def save_once(path, contents):
    """Publish a complete file atomically; never replace an existing artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != contents:
            raise ValueError("Existing artifact differs: " + str(path))
        return
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(name, path)
        except FileExistsError:
            if path.read_text() != contents:
                raise ValueError("Concurrent artifact differs: " + str(path))
    finally:
        os.unlink(name)


def patch_no_critic(source):
    """Change only the terminal scorer and its descriptive trace metadata."""
    parsed = ast.parse(source)
    functions = [
        node
        for node in parsed.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "critic_guided_tree_search"
    ]
    if len(functions) != 1:
        raise ValueError("Expected one archived beam-search function")
    node = functions[0]
    lines = source.splitlines(keepends=True)
    function = "".join(lines[node.lineno - 1 : node.end_lineno])
    old = """    critic.score_nodes(query=query, nodes=completed, evidence_context=context, stage="final_rerank")
    assign_search_scores(
        completed,
        mode=search_score_mode,
        critic_weight=critic_weight,
        generator_weight=generator_weight,
        length_penalty=length_penalty,
    )"""
    new = """    if critic is not None:
        raise ValueError("This experiment forbids a critic")
    assign_generator_only_scores(completed, length_penalty=length_penalty)"""
    replacements = {
        old: new,
        '"algorithm": "component_level_generator_guided_beam_final_critic_rerank"': '"algorithm": "component_level_generator_only_beam"',
        '"final_critic_reranking": True': '"final_critic_reranking": False',
        '"critic_policy": "final_rerank_only"': '"critic_policy": "disabled"',
        'f"[SEARCH] final critic rerank: scoring all ': 'f"[SEARCH] generator ranking: scoring all ',
        "      - every completed path is scored by the critic exactly at final reranking;": "      - completed paths use average generator log probability minus tool penalty;",
        "      - post-selection critic analysis is explanation-only.": "      - no critic is instantiated or called.",
        "            float(n.critic_raw if n.critic_raw is not None else -1e30),\n": "",
    }
    for before, after in replacements.items():
        if function.count(before) != 1:
            raise ValueError("Archived beam implementation changed at patch: " + before[:80])
        function = function.replace(before, after, 1)
    tree = ast.parse(function)
    if any(
        isinstance(item, ast.Attribute)
        and isinstance(item.value, ast.Name)
        and item.value.id == "critic"
        for item in ast.walk(tree)
    ):
        raise ValueError("A critic method remains in the patched search")
    if any(
        isinstance(item, ast.Call)
        and isinstance(item.func, ast.Name)
        and item.func.id == "assign_search_scores"
        for item in ast.walk(tree)
    ):
        raise ValueError("Hybrid scoring remains in the patched search")
    lines[node.lineno - 1 : node.end_lineno] = [function]
    patched = "".join(lines)
    if patched.count("FINAL_CRITIC_RERANKING_ENABLED = True") != 1:
        raise ValueError("Expected archived final-critic constant")
    return patched.replace(
        "FINAL_CRITIC_RERANKING_ENABLED = True", "FINAL_CRITIC_RERANKING_ENABLED = False", 1
    )


def import_patched(source_path, patched):
    name = "v10_bfcl_swe_generator_only_search"
    module = types.ModuleType(name)
    module.__file__ = str(source_path)
    sys.modules[name] = module
    exec(compile(patched, str(source_path), "exec"), module.__dict__)
    if module.SEARCH_CRITIC_ENABLED or module.FINAL_CRITIC_RERANKING_ENABLED:
        raise ValueError("Critic flags must both be false")
    return module


def check_result(result, row, protocol_sha):
    if (
        result["source"] != row["source"]
        or result["task_id"] != row["task_id"]
        or result["input_row_sha256"] != digest(row)
        or result["protocol_sha256"] != protocol_sha
    ):
        raise ValueError("Cached prediction belongs to a different experiment")
    ranking = result["ranked"]
    if not 1 <= len(ranking) <= 10:
        raise ValueError("Expected one to ten generated configurations")
    models, tools = ({item["token"] for item in row[key]} for key in ("models", "tools"))
    seen = set()
    scores = []
    for candidate in ranking:
        key = candidate["llm"], tuple(sorted(candidate["tools"]))
        if (
            key in seen
            or key[0] not in models
            or not set(key[1]) <= tools
            or len(key[1]) != len(set(key[1]))
        ):
            raise ValueError("Duplicate or invalid generated configuration")
        seen.add(key)
        score, logprob = candidate["score"], candidate["generator_average_logprob"]
        if not math.isfinite(score) or not math.isfinite(logprob):
            raise ValueError("Nonfinite generator score")
        if not math.isclose(score, logprob - 0.1 * len(key[1]), abs_tol=1e-7):
            raise ValueError("Unexpected generator-only ranking formula")
        scores.append(score)
    if scores != sorted(scores, reverse=True):
        raise ValueError("Predictions are not sorted by generator score")
    if (
        result["search_critic_enabled"]
        or result["final_critic_reranking"]
        or result["critic_calls"] != 0
    ):
        raise ValueError("Unexpected critic use")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "inputs", "adapter", "base-model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--score-batch-size", type=int, default=4)
    parser.add_argument("--expected-scorer-sha256", default=LOCAL_SCORER_SHA)
    parser.add_argument("--expected-adapter-sha256", help="Optional digest for the initial adapter")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards or args.score_batch_size < 1:
        parser.error("Invalid shard index/count or phrase-scoring batch size")
    args.project = args.project.resolve()
    sys.path.insert(0, str(args.project))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from experiments.transfer.beam import SEARCH_SETTINGS
    from training.generator import compact_context
    from experiments.transfer.beam import build_input
    import torch

    rows = [json.loads(line) for line in args.inputs.read_text().splitlines() if line.strip()]
    if not rows or len({(row["source"], row["task_id"]) for row in rows}) != len(rows):
        raise ValueError("Expected nonempty, unique inference tasks")
    if any(set(row) != {"source", "task_id", "query", "models", "tools"} for row in rows):
        raise ValueError("Inference inputs may contain only query and candidate inventory")
    source_path = args.project / "inference/run_infer_v13_batch_eval_sota.py"
    if sha(source_path) != args.expected_scorer_sha256:
        raise ValueError("Generator beam source differs from the declared hash")
    patched = patch_no_critic(source_path.read_text())
    provenance = json.loads((args.adapter / "training_provenance.json").read_text())
    adapter_sha = sha(args.adapter / "adapter_model.safetensors")
    initial_sha = provenance.get("initial_adapter_sha256", adapter_sha)
    if args.expected_adapter_sha256 and initial_sha != args.expected_adapter_sha256:
        raise ValueError("Initial adapter digest differs from the requested value")
    if provenance.get("adapter_sha256", adapter_sha) != adapter_sha:
        raise ValueError("Selected adapter differs from training provenance")
    context_sha = sha(Path(compact_context.__file__))
    if context_sha != provenance["context_sha256"]:
        raise ValueError("Training and inference compact-context renderers differ")
    settings = {
        **SEARCH_SETTINGS,
        "critic_weight": 0.0,
        "progress": False,
        "phrase_score_batch_size": args.score_batch_size,
    }
    if settings["num_results"] != 10 or settings["length_penalty"] != 0.1:
        raise ValueError("Unexpected result cap or length penalty")
    bound_files = [
        "adapter_config.json",
        "training_provenance.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
    ]
    protocol = {
        "initial_adapter_sha256": initial_sha,
        "adapter_sha256": adapter_sha,
        "adapter": str(args.adapter.resolve()),
        "base_model": str(args.base_model.resolve()),
        "base_config_sha256": sha(args.base_model / "config.json"),
        "adapter_metadata_sha256": {
            name: sha(args.adapter / name) for name in bound_files if (args.adapter / name).exists()
        },
        "input_sha256": sha(args.inputs),
        "input_tasks": len(rows),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "context_sha256": context_sha,
        "source_sha256": sha(source_path),
        "patched_source_sha256": hashlib.sha256(patched.encode()).hexdigest(),
        "inference_code_sha256": sha(Path(__file__)),
        "search_settings": settings,
        "max_prompt_tokens": provenance["max_prompt_tokens"],
        "critic_loaded": False,
        "critic_calls": 0,
        "ranking": "generator_average_logprob - 0.1 * number_of_tools",
        "seed": 42,
        "dtype": "bfloat16",
        "test_labels_loaded": False,
    }
    protocol_sha = digest(protocol)
    save_once(args.output.with_suffix(".protocol.json"), serialized(protocol) + "\n")
    save_once(args.output.with_suffix(".search_source.py"), patched)
    cache = args.output.with_suffix(".per_sample")
    assigned = rows[args.shard_index :: args.num_shards]
    records, pending = {}, []
    for row in assigned:
        key = row["source"], row["task_id"]
        destination = cache / (digest(list(key)) + ".json")
        if destination.exists():
            result = json.loads(destination.read_text())
            check_result(result, row, protocol_sha)
            records[key] = result
        else:
            pending.append((row, destination))
    print(
        serialized(
            {
                "stage": "resume_check",
                "expected": len(assigned),
                "cached": len(records),
                "pending": len(pending),
                "protocol_sha256": protocol_sha,
            }
        ),
        flush=True,
    )
    if pending:
        random.seed(42)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        scorer = import_patched(source_path, patched)
        tokenizer = scorer.load_tokenizer_peft_aware(str(args.adapter), str(args.base_model))
        model = scorer._load_model_peft_aware(
            str(args.adapter),
            base_model_name=str(args.base_model),
            torch_dtype="bfloat16",
            device_map="cuda:0",
            token=False,
        )
        model.eval()
        with torch.inference_mode():
            for row, destination in pending:
                started = time.monotonic()
                context, prompt, models, tools = build_input(
                    row, compact_context, tokenizer, int(provenance["max_prompt_tokens"])
                )
                parsed_models, parsed_tools = scorer.extract_candidates_from_context(context)
                if parsed_models != models or set(parsed_tools) != set(tools):
                    raise ValueError("Beam parser changed the candidate inventory")
                if len(prompt) >= model.config.max_position_embeddings:
                    raise ValueError("Prompt exceeds the model context window")
                ids = torch.tensor([prompt], device=model.device)
                nodes, trace = scorer.critic_guided_tree_search(
                    model,
                    tokenizer,
                    {"input_ids": ids, "attention_mask": torch.ones_like(ids)},
                    query=row["query"],
                    context=context,
                    critic=None,
                    **settings,
                )
                if any(node.critic_raw is not None or node.critic_sigmoid is not None for node in nodes):
                    raise ValueError("A generated node unexpectedly received a critic score")
                result = {
                    "source": row["source"],
                    "task_id": row["task_id"],
                    "ranked": [
                        {
                            "llm": node.llm,
                            "tools": list(node.tools),
                            "score": node.search_score,
                            "generator_average_logprob": node.generator_avg_logprob,
                        }
                        for node in nodes
                    ],
                    "input_row_sha256": digest(row),
                    "protocol_sha256": protocol_sha,
                    "adapter_sha256": adapter_sha,
                    "prompt_token_ids_sha256": digest(prompt),
                    "prompt_tokens": len(prompt),
                    "generated_nodes": trace["generated_node_count"],
                    "completed_candidates": trace["final_rerank_candidate_count"],
                    "search_critic_enabled": trace["search_critic_enabled"],
                    "final_critic_reranking": trace["final_critic_reranking"],
                    "critic_calls": 0,
                    "elapsed_sec": time.monotonic() - started,
                }
                check_result(result, row, protocol_sha)
                save_once(destination, serialized(result) + "\n")
                records[(row["source"], row["task_id"])] = result
                print(
                    serialized(
                        {
                            "stage": "prediction_complete",
                            "task_id": row["task_id"],
                            "completed": len(records),
                            "expected": len(assigned),
                            "elapsed_sec": result["elapsed_sec"],
                        }
                    ),
                    flush=True,
                )
    contents = "".join(serialized(records[(row["source"], row["task_id"])]) + "\n" for row in assigned)
    save_once(args.output, contents)
    save_once(
        args.output.with_suffix(".COMPLETE.json"),
        serialized(
            {
                "tasks": len(assigned),
                "protocol_sha256": protocol_sha,
                "predictions_sha256": sha(args.output),
                "critic_calls": 0,
            }
        )
        + "\n",
    )
    print(
        serialized({"stage": "complete", "tasks": len(assigned), "output": str(args.output)}), flush=True
    )


if __name__ == "__main__":
    main()
