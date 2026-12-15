#!/usr/bin/env python3
"""Query-only constrained hierarchical-code beam search for complete bundles.

Only valid code-trie continuations are proposed. An already completed tool
cannot be selected twice. EOT completions enter a separate pool at complete-tool
boundaries, so EOT never prematurely removes an unfinished tool prefix. Scores
always use the original, unmasked full-vocabulary softmax.
"""

from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import time

from common import (
    END_ID,
    PROMPT_POLICY,
    VERSION,
    build_prompt,
    digest,
    read_rows,
    sha,
    validate_codes,
    verify_checkpoint_manifest,
    write_json,
    write_rows,
)
from training.generator.compact_context import query_key
from lm_checkpoint import load_causal_checkpoint

SCHEMA = "toolweaver_bundle_candidates_v1"


class CodeTrie:
    def __init__(self, tools):
        self.nodes = {(): {"children": {}, "descendants": set()}}
        lengths = {len(tool["code_token_ids"]) for tool in tools}
        if len(lengths) != 1 or not lengths or min(lengths) < 1:
            raise ValueError("All hierarchical identifiers must have one fixed, nonzero code length")
        self.code_length = lengths.pop()
        for index, tool in enumerate(tools):
            prefix = ()
            self.nodes[prefix]["descendants"].add(index)
            for token in tool["code_token_ids"]:
                following = prefix + (token,)
                self.nodes[prefix]["children"][token] = following
                self.nodes.setdefault(following, {"children": {}, "descendants": set()})[
                    "descendants"
                ].add(index)
                prefix = following
            if "terminal" in self.nodes[prefix]:
                raise ValueError("Two executable tools share a code; constrained decode is ambiguous")
            self.nodes[prefix]["terminal"] = index

    def allowed(self, prefix, used):
        node = self.nodes[tuple(prefix)]
        used = set(used)
        return [
            token
            for token, following in node["children"].items()
            if self.nodes[following]["descendants"] - used
        ]


def beam_candidates(next_scores, tools, *, beam_width=8, min_tools=1, max_tools=6):
    """Dependency-free search bookkeeping, shared by inference and smoke checks.

    next_scores(prefixes, allowed_options, score_eot) returns one dictionary of
    allowed token -> full-vocab logprob and one EOT logprob per prefix. EOT is
    queried only at complete-tool boundaries, never within an identifier.
    """
    if not 1 <= min_tools <= max_tools <= len(tools) or beam_width < 1:
        raise ValueError("Invalid bundle cardinality or beam width")
    trie = CodeTrie(tools)
    active = [
        {
            "code_token_ids": [],
            "tool_indexes": [],
            "tool_logprobs": [],
            "partial_logprob": 0.0,
            "code_prefix": [],
            "path_score": 0.0,
        }
    ]
    completed = []
    for step in range(max_tools * trie.code_length + 1):
        boundary = step % trie.code_length == 0
        depth = step // trie.code_length
        allowed = [
            trie.allowed(row["code_prefix"], row["tool_indexes"])
            if step < max_tools * trie.code_length
            else []
            for row in active
        ]
        values = next_scores(
            [row["code_token_ids"] for row in active], allowed, boundary and depth >= min_tools
        )
        if len(values) != len(active):
            raise ValueError("Scorer returned a different number of prefix scores")
        children = []
        for parent_order, (row, options, (scores, end)) in enumerate(zip(active, allowed, values)):
            if boundary and depth >= min_tools:
                if not math.isfinite(end) or end > 1e-6:
                    raise ValueError("EOT requires its finite full-vocabulary log probability")
                completed.append({**row, "eos_logprob": end, "logprob_sum": row["path_score"] + end})
            if any(
                token not in options or not math.isfinite(value) or value > 1e-6
                for token, value in scores.items()
            ):
                raise ValueError("Scorer returned an illegal code continuation or log probability")
            for option_order, (token, logprob) in enumerate(scores.items()):
                prefix = row["code_prefix"] + [token]
                indexes = list(row["tool_indexes"])
                tool_logs = list(row["tool_logprobs"])
                partial = row["partial_logprob"] + logprob
                if len(prefix) == trie.code_length:
                    index = trie.nodes[tuple(prefix)]["terminal"]
                    if index in indexes:
                        raise ValueError("Constrained beam generated a repeated executable tool")
                    indexes.append(index)
                    tool_logs.append(partial)
                    partial = 0.0
                    prefix = []
                children.append(
                    {
                        "code_token_ids": row["code_token_ids"] + [token],
                        "tool_indexes": indexes,
                        "tool_logprobs": tool_logs,
                        "partial_logprob": partial,
                        "code_prefix": prefix,
                        "path_score": row["path_score"] + logprob,
                        "tie_order": (parent_order, option_order),
                    }
                )
        if step == max_tools * trie.code_length:
            break
        if not children:
            raise ValueError("No valid unfinished tool-code continuation remains")
        children.sort(key=lambda row: (-row["path_score"], row["tie_order"]))
        active = [
            {key: value for key, value in row.items() if key != "tie_order"}
            for row in children[:beam_width]
        ]
    unique = {}
    for row in completed:
        key = tuple(sorted(row["tool_indexes"]))
        if key not in unique or row["logprob_sum"] > unique[key]["logprob_sum"]:
            unique[key] = row
    candidates = []
    for row in unique.values():
        order = [tools[index]["output_token"] for index in row["tool_indexes"]]
        ids = row["code_token_ids"]
        candidates.append(
            {
                "candidate_id": digest(ids),
                "tool_order": order,
                "tool_tokens": order,
                "canonical_tool_order": [tools[index]["canonical_id"] for index in row["tool_indexes"]],
                "tool_count": len(order),
                "code_token_count": len(ids),
                "token_count": len(ids) + 1,
                "tool_code_token_ids": [tools[index]["code_token_ids"] for index in row["tool_indexes"]],
                "code_token_ids": ids,
                "generated_token_ids": ids + [END_ID],
                "tool_logprobs": row["tool_logprobs"],
                "eos_logprob": row["eos_logprob"],
                "logprob_sum": row["logprob_sum"],
                "mean_logprob": row["logprob_sum"] / (len(ids) + 1),
                "tool_length_denominator": len(order) + 1,
            }
        )
    return candidates, len(completed)


def generate(model, tokenizer, query, tools, args):
    import torch

    prompt = tokenizer(build_prompt(tokenizer, query), add_special_tokens=False)["input_ids"]
    if len(prompt) > args.max_input_tokens:
        raise ValueError("Complete query exceeds declared inference budget; no truncation is allowed")
    if not prompt or prompt[0] != tokenizer.bos_token_id or prompt.count(tokenizer.bos_token_id) != 1:
        raise ValueError("Inference prompt must contain exactly one BOS")
    device = model.get_input_embeddings().weight.device
    scoring_model = model.get_base_model() if hasattr(model, "peft_config") else model
    signature = inspect.signature(scoring_model.forward).parameters
    logits_option = (
        {"logits_to_keep": 1}
        if "logits_to_keep" in signature
        else ({"num_logits_to_keep": 1} if "num_logits_to_keep" in signature else {})
    )

    def next_scores(prefixes, allowed, score_eot):
        output_rows = []
        for offset in range(0, len(prefixes), args.forward_batch_size):
            group = prefixes[offset : offset + args.forward_batch_size]
            ids = torch.tensor([prompt + prefix for prefix in group], dtype=torch.long, device=device)
            with torch.inference_mode():
                output = model(
                    input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, **logits_option
                )
                probabilities = torch.log_softmax(output.logits[:, -1, :].float(), dim=-1)
                ends = probabilities[:, END_ID].cpu().tolist() if score_eot else [None] * len(group)
                for local, options in enumerate(allowed[offset : offset + len(group)]):
                    # Stable ordering breaks tied scores by the fixed trie order.
                    option_ids = torch.tensor(options, dtype=torch.long, device=device)
                    scores = probabilities[local].index_select(0, option_ids)
                    order = torch.argsort(scores, descending=True, stable=True)[: args.beam_width]
                    token_values = option_ids[order].cpu().tolist()
                    score_values = scores[order].cpu().tolist()
                    output_rows.append((dict(zip(token_values, score_values)), ends[local]))
                del output, probabilities
        return output_rows

    candidates, count = beam_candidates(
        next_scores,
        tools,
        beam_width=args.beam_width,
        min_tools=args.min_tools,
        max_tools=args.max_tools,
    )
    return {
        "candidates": candidates,
        "ordered_completion_count": count,
        "distinct_bundles": len(candidates),
        "prompt_token_count": len(prompt),
        "prompt_ids_sha256": digest(prompt),
    }


def query_cases(path):
    cases = {}
    for row in read_rows(path):
        query = query_key(row["query"])
        if not query:
            raise ValueError("Empty query in manifest")
        case_id = hashlib.sha256(query.encode()).hexdigest()
        if row.get("case_id") is not None and row["case_id"] != case_id:
            raise ValueError("Manifest case ID does not equal its normalized query hash")
        cases.setdefault(query, {"case_id": case_id, "query": query})
    return list(cases.values())


def run(args):
    catalog_path, codes_path = args.data_dir / "catalog.json", args.data_dir / "tool_codes.json"
    catalog, codes = json.loads(catalog_path.read_text()), json.loads(codes_path.read_text())
    rows = validate_codes(codes, catalog)
    training_path = args.model_dir / "training_provenance.json"
    training = json.loads(training_path.read_text())
    if (
        training.get("stage") != "toolweaver_bundle"
        or training.get("status") != "completed"
        or training.get("tool_codes_sha256") != sha(codes_path)
    ):
        raise ValueError("Require a completed ToolWeaver bundle checkpoint with this code map")
    checkpoint_receipt = verify_checkpoint_manifest(args.model_dir)
    cases = query_cases(args.manifest)
    if args.expected_cases is not None and len(cases) != args.expected_cases:
        raise ValueError("Query count differs from the declared frozen manifest")
    config_path = args.model_dir / "config.json"
    config = json.loads(config_path.read_text())
    if (
        args.max_input_tokens + codes["code_length"] * args.max_tools + 1
        > config["max_position_embeddings"]
    ):
        raise ValueError("Full query plus code/EOT generation exceeds checkpoint context")
    weights = [
        path
        for path in sorted(args.model_dir.iterdir())
        if path.is_file()
        and (
            path.suffix == ".safetensors"
            or path.name.startswith("pytorch_model")
            and path.suffix == ".bin"
        )
    ]
    protocol = {
        "version": VERSION,
        "model_dir": str(args.model_dir.resolve()),
        "checkpoint_fingerprint": checkpoint_receipt["checkpoint_fingerprint"],
        "checkpoint_manifest_sha256": sha(args.model_dir / "checkpoint_manifest.json"),
        "training_provenance_sha256": sha(training_path),
        "model_config_sha256": sha(config_path),
        "weights": [{"name": path.name, "bytes": path.stat().st_size} for path in weights],
        "catalog_sha256": sha(catalog_path),
        "tool_codes_sha256": sha(codes_path),
        "checkpoint_epoch": training.get("checkpoint_epoch"),
        "checkpoint_global_step": training.get("checkpoint_global_step"),
        "prompt_policy": PROMPT_POLICY,
        "beam_width": args.beam_width,
        "min_tools": args.min_tools,
        "max_tools": args.max_tools,
        "code_length": codes["code_length"],
        "max_input_tokens": args.max_input_tokens,
        "decoder_sha256": sha(Path(__file__)),
        "score": "sum of original unmasked code-token and EOT log probabilities",
        "completion_policy": "save EOT at complete-tool boundaries independently of unfinished beam pruning",
        "tool_logprobs": "sum of hierarchical code-token logprobs for each complete tool",
        "token_count": "actual code tokens plus EOT; length calibration uses tool_count+1",
        "reference_fields_used": False,
        "references_in_prompt": False,
        "deduplication": "unordered executable tool set; retain highest-score ordering",
    }
    metadata = {
        "schema_version": SCHEMA,
        "split": args.split,
        "protocol": protocol,
        "manifest_sha256": sha(args.manifest),
        "ordered_case_ids": [case["case_id"] for case in cases],
        "expected_cases": len(cases),
    }
    fingerprint = digest(metadata)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output_dir / "experiment_metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError("Saved candidate directory belongs to a different frozen experiment")
    write_json(metadata_path, metadata)
    sample_dir = args.output_dir / "per_sample"
    sample_dir.mkdir(exist_ok=True)
    if not args.merge_only:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        if tokenizer("<|eot_id|>", add_special_tokens=False)["input_ids"] != [END_ID]:
            raise ValueError("Llama3 EOT convention changed")
        tools = []
        for row in rows:
            ids = [
                tokenizer(token, add_special_tokens=False)["input_ids"] for token in row["code_tokens"]
            ]
            if any(len(values) != 1 for values in ids):
                raise ValueError("A learned code is no longer a single vocabulary token")
            tools.append(dict(row, code_token_ids=[values[0] for values in ids]))
        model = (
            load_causal_checkpoint(
                args.model_dir,
                tokenizer,
                torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
                local_files_only=True,
            )
            .to(args.device)
            .eval()
        )
        for index, case in enumerate(cases):
            if index % args.shard_count != args.shard_index:
                continue
            destination = sample_dir / (case["case_id"] + ".json")
            if destination.exists():
                saved = json.loads(destination.read_text())
                if saved.get("experiment_sha256") != fingerprint or saved.get("query") != case["query"]:
                    raise ValueError("Saved query result belongs to a different experiment")
                continue
            start = time.time()
            try:
                result = generate(model, tokenizer, case["query"], tools, args)
                prediction = {**case, "schema_version": SCHEMA, "ok": True, "error": None, **result}
            except Exception as error:
                prediction = {
                    **case,
                    "schema_version": SCHEMA,
                    "ok": False,
                    "error": f"{type(error).__name__}: {error}",
                    "candidates": [],
                }
            prediction.update(experiment_sha256=fingerprint, elapsed_seconds=time.time() - start)
            write_json(destination, prediction)
            print(
                json.dumps(
                    {
                        "index": index,
                        "case_id": case["case_id"],
                        "ok": prediction["ok"],
                        "candidate_count": len(prediction["candidates"]),
                    }
                ),
                flush=True,
            )
    if args.merge_only or args.shard_count == 1:
        predictions = []
        for case in cases:
            path = sample_dir / (case["case_id"] + ".json")
            if not path.exists():
                raise ValueError("Incomplete query coverage; cannot merge missing case files")
            row = json.loads(path.read_text())
            if row.get("query") != case["query"] or row.get("experiment_sha256") != fingerprint:
                raise ValueError("Saved candidate row differs from its exact manifest or experiment")
            predictions.append(row)
        write_rows(args.output_dir / "candidates.jsonl", predictions)
        write_json(
            args.output_dir / "merge_receipt.json",
            {
                "output_sha256": sha(args.output_dir / "candidates.jsonl"),
                "metadata_sha256": sha(metadata_path),
                "num_cases": len(predictions),
            },
        )
        print(
            json.dumps(
                {"queries": len(predictions), "failures": sum(not row["ok"] for row in predictions)}
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, required=True, help="Prefer the shared label-free *_queries.jsonl"
    )
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-cases", type=int)
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--min-tools", type=int, default=1)
    parser.add_argument("--max-tools", type=int, default=6)
    parser.add_argument("--max-input-tokens", type=int, default=8179)
    parser.add_argument("--forward-batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count or min(args.forward_batch_size, args.beam_width) < 1:
        parser.error("Invalid shard assignment or forward/beam size")
    run(args)
