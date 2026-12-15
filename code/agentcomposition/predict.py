"""Check a retrieval JSONL file or run constrained search on its candidate sets."""

import argparse
import json
import math
import sys
from pathlib import Path

from training.generator.compact_context import build_prompt, components


EXAMPLE = {
    "query_id": "demo",
    "query": "Which trains leave in the next hour?",
    "context": (
        "cf_retrieved_llm:\n  <LLM_A> [1], <LLM_B> [2]\n"
        "cf_retrieved_tool_bundle:\n  {<<Rail&&Departures>>} [3]\n"
        "semantic_retrieved_tool:\n  <<Rail&&Departures>> [4], <<Rail&&Fares>> [5]\n"
        "evidence:\n  [4] token=<<Rail&&Departures>> | desc=List departures by station.\n"
        "  [5] token=<<Rail&&Fares>> | desc=Look up ticket prices."
    ),
}


def read_queries(lines):
    """Accept raw retrieval text or the original nested context.text field."""
    seen = set()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Line {number}: {error.msg}") from error
        if not isinstance(row, dict):
            raise ValueError(f"Line {number}: expected a JSON object")
        qid = row.get("query_id", row.get("sample_id", number))
        query, context = row.get("query"), row.get("context")
        if isinstance(context, dict):
            context = context.get("text")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Line {number}: missing query text")
        if not isinstance(context, str) or not components(context)[0]:
            raise ValueError(f"Line {number}: context must contain a <LLM_name> candidate")
        if type(qid) not in (str, int) or not str(qid).strip() or str(qid) in seen:
            raise ValueError(f"Line {number}: missing, invalid or duplicate query_id")
        seen.add(str(qid))
        yield str(qid), query, context
    if not seen:
        raise ValueError("No queries found")


class CompletedPool:
    """Keep every completed configuration before the legacy search limits its output."""

    def score_nodes(self, *, nodes, stage, **kwargs):
        if stage != "final_rerank" or not all(node.is_complete for node in nodes):
            raise ValueError("Expected completed paths at final reranking")
        self.nodes = list(nodes)


def expand(search, model, tokenizer, ids, nodes, backbones, batch_size):
    """Cross ordered bundles with retrieved backbones, then rescore every path."""
    from inference.sequence_scores import score_expanded_products

    orders = dict.fromkeys(tuple(node.tools) for node in nodes)
    products = [
        {"product_id": f"{i}-{j}", "model": backbone, "tool_order": tools}
        for i, tools in enumerate(orders)
        for j, backbone in enumerate(backbones[:10])
    ]
    scored = score_expanded_products(
        search,
        model,
        tokenizer,
        prompt_token_ids=ids,
        products=products,
        score_batch_size=batch_size,
    )
    expanded = [
        search.SearchNode(
            node_id=p["product_id"],
            parent_id="",
            depth=len(p["tool_order"]),
            llm=p["model"],
            tools=tuple(p["tool_order"]),
            suffix_ids=p["seq_suffix_ids"],
            generator_logprob=p["generator_logprob"],
            generator_token_count=p["generator_token_count"],
            last_action="<SPECIAL_END>",
            is_complete=True,
        )
        for p in scored
    ]
    return search.deduplicate_nodes(expanded, by_tool_set=True)


def rank(search, nodes, query, context, args):
    if args.mode == "generator":
        search.assign_generator_only_scores(nodes, length_penalty=args.length_penalty)
    else:
        # The service client's score cache is keyed by configuration, so isolate queries.
        client = search.BundleCriticClient(args.critic_url)
        client.score_nodes(query=query, nodes=nodes, evidence_context=context, stage="final_rerank")
        if args.mode == "critic":
            for node in nodes:
                node.search_score = node.critic_raw
        else:
            search.assign_search_scores(
                nodes,
                mode="hybrid",
                critic_weight=args.critic_weight,
                generator_weight=args.generator_weight,
                length_penalty=args.length_penalty,
            )
    nodes.sort(key=lambda n: (n.search_score, n.critic_raw or 0, n.generator_avg_logprob), reverse=True)
    return [
        {
            "rank": i,
            "llm_token": node.llm,
            "tool_tokens": list(node.tools),
            "generator_avg_logprob": node.generator_avg_logprob,
            "critic_raw": node.critic_raw,
            "final_score": node.search_score,
        }
        for i, node in enumerate(nodes[: args.top_k], 1)
    ]


def execute(rows, args):
    import torch
    from inference import run_infer_v13_batch_eval_sota as search

    tokenizer = search.load_tokenizer_peft_aware(args.model_dir, args.base_model)
    model = search._load_model_peft_aware(
        args.model_dir,
        base_model_name=args.base_model,
        torch_dtype=args.dtype,
        device_map=args.device_map,
        token=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for qid, query, context in rows:
            prompt, _ = build_prompt(context, query, tokenizer, args.max_prompt_tokens)
            ids = tokenizer.encode(prompt, add_special_tokens=True)
            if len(ids) >= model.config.max_position_embeddings:
                raise ValueError(f"{qid}: prompt fills the model context window")
            tokens = torch.tensor([ids], dtype=torch.long, device=model.device)
            pool = CompletedPool()
            # Only the completed pool is used. All ranking happens below, after
            # the optional expansion, with no critic calls during beam search.
            search.critic_guided_tree_search(
                model,
                tokenizer,
                {"input_ids": tokens},
                query=query,
                context=context,
                critic=pool,
                tool_sep_token="<TOOL_SEP>",
                end_token="<SPECIAL_END>",
                tool_empty_token="<TOOL_EMPTY>",
                min_tools=1,
                max_tools=args.max_tools,
                llm_branch_factor=args.root_proposals or args.proposals,
                tool_branch_factor=args.proposals,
                retain_ratio=args.retain_ratio,
                min_beam_size=args.beam_min,
                max_beam_size=args.beam_max,
                num_results=args.top_k,
                complete_pool_size=args.top_k,
                search_score_mode="hybrid",
                critic_weight=0,
                generator_weight=1,
                length_penalty=0,
                empty_penalty=args.empty_penalty,
                dedup_tool_sets=True,
                phrase_score_batch_size=args.batch_size,
                progress=False,
            )
            nodes = pool.nodes
            if args.cartesian:
                backbones, _ = search.extract_candidates_from_context(context)
                if args.backbone_order == "generator":
                    from inference.likelihood import score_candidates

                    with torch.no_grad():
                        scores = score_candidates(
                            search,
                            model,
                            tokenizer,
                            prefix_ids=tokens,
                            prefix_mask=torch.ones_like(tokens),
                            candidate_ids=backbones,
                            leading_space=False,
                            score_batch_size=args.batch_size,
                        )
                    backbones = [
                        name
                        for name, _ in sorted(
                            zip(backbones, scores["mean_logprobs"]), key=lambda item: -item[1]
                        )
                    ]
                nodes = expand(search, model, tokenizer, ids, nodes, backbones, args.batch_size)
            result = {
                "query_id": qid,
                "mode": args.mode,
                "cartesian": args.cartesian,
                "backbone_order": args.backbone_order if args.cartesian else None,
                "pool_size": len(nodes),
                "results": rank(search, nodes, query, context, args),
            }
            out.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="JSONL with query and context")
    source.add_argument("--example", action="store_true", help="Use and print a synthetic JSONL row")
    cli.add_argument("--execute", action="store_true", help="Load the model and write predictions")
    cli.add_argument("--output", type=Path, help="New JSONL file for predictions")
    cli.add_argument("--model-dir", help="Generator model or PEFT adapter directory")
    cli.add_argument("--base-model", default="", help="Optional base model for a PEFT adapter")
    cli.add_argument("--device-map", default="auto")
    cli.add_argument("--dtype", default="auto", choices=("auto", "float32", "float16", "bfloat16"))
    cli.add_argument("--mode", default="generator", choices=("generator", "critic", "fusion"))
    cli.add_argument("--critic-url", help="Critic service base URL for critic and fusion modes")
    cli.add_argument(
        "--cartesian", action="store_true", help="Rescore each tool order with up to ten backbones"
    )
    cli.add_argument(
        "--backbone-order",
        choices=("retrieval", "generator"),
        default="retrieval",
        help="How to select the ten backbones for --cartesian",
    )
    cli.add_argument("--proposals", type=int, default=5, help="Maximum proposals per step")
    cli.add_argument(
        "--root-proposals", type=int, help="Optional override for the initial backbone step"
    )
    cli.add_argument("--beam-min", type=int, default=1)
    cli.add_argument("--beam-max", type=int, default=2)
    cli.add_argument("--retain-ratio", type=float, default=0.4)
    cli.add_argument("--max-tools", type=int, default=6)
    cli.add_argument("--top-k", type=int, default=10)
    cli.add_argument("--empty-penalty", type=float, default=10)
    cli.add_argument(
        "--length-penalty", type=float, help="Per tool, default 0.1 in fusion and 0 otherwise"
    )
    cli.add_argument("--critic-weight", type=float, default=0.5, help="Fusion only")
    cli.add_argument("--generator-weight", type=float, default=0.15, help="Fusion only")
    cli.add_argument("--max-prompt-tokens", type=int, default=6144)
    cli.add_argument("--batch-size", type=int, default=8, help="Candidate scoring batch size")
    args = cli.parse_args()
    if args.backbone_order == "generator" and not args.cartesian:
        cli.error("--backbone-order generator needs --cartesian")
    if args.length_penalty is None:
        args.length_penalty = 0.1 if args.mode == "fusion" else 0
    if min(args.max_tools, args.top_k, args.proposals, args.max_prompt_tokens, args.batch_size) < 1:
        cli.error("Proposal, tool, result, token and batch limits must be positive")
    if args.root_proposals is not None and args.root_proposals < 1:
        cli.error("--root-proposals must be positive")
    if not 1 <= args.beam_min <= args.beam_max or not 0 < args.retain_ratio <= 1:
        cli.error("Use 1 <= beam-min <= beam-max and 0 < retain-ratio <= 1")
    if args.mode == "critic" and args.length_penalty:
        cli.error("Critic mode uses raw scores. Use --mode fusion for a length penalty.")
    weights = (args.empty_penalty, args.length_penalty, args.critic_weight, args.generator_weight)
    if not all(math.isfinite(w) and w >= 0 for w in weights):
        cli.error("Weights and penalties must be finite and nonnegative")
    try:
        if args.example:
            example = json.dumps(EXAMPLE)
            print(example)
            rows = list(read_queries([example]))
        else:
            with args.input.open(encoding="utf-8-sig") as stream:
                rows = list(read_queries(stream))
    except (OSError, ValueError) as error:
        cli.error(str(error))
    if not args.execute:
        print(f"Checked {len(rows)} input row(s). No models loaded or services called.", file=sys.stderr)
        return
    if not args.model_dir or not args.output:
        cli.error("--execute requires --model-dir and --output")
    if args.output.exists():
        cli.error("Choose a new output path")
    if args.mode != "generator" and not args.critic_url:
        cli.error("--critic-url is required to execute critic or fusion mode")
    execute(rows, args)


if __name__ == "__main__":
    main()
