#!/usr/bin/env python3
"""Rescore complete Cartesian configuration paths under the frozen generator.

The original exact prompt is prefetched once. Every complete continuation is
teacher-forced from an independent copy of that KV cache. Model, ordered tool,
and SPECIAL_END tokens earn their original unmasked log probabilities; TOOL_SEP
conditions subsequent tokens but earns no score, matching the native beam.
This module loads no model, checkpoint, API client, or reference labels.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from typing import Mapping, Sequence


VERSION = "ours_cartesian_complete_path_logprob_v1"
SEP = "<TOOL_SEP>"
END = "<SPECIAL_END>"
EMPTY = "<TOOL_EMPTY>"
_MODEL = re.compile(r"<LLM_[^<>\n]+>")
_TOOL = re.compile(r"<<[^<>\n]+>>|<TOOL_[^<>\n]+>")


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def encode_product(scorer_module, tokenizer, product: Mapping) -> dict:
    """Assemble native phrase tokenizations, preserving the original tool order."""
    product_id = product.get("product_id", product.get("candidate_id"))
    if not isinstance(product_id, str) or not product_id:
        raise ValueError("Every product requires a nonempty product_id/candidate_id")
    if product.get("candidate_id", product_id) != product_id:
        raise ValueError("product_id/candidate_id disagree")
    model_id = product.get("new_model", product.get("model"))
    if not isinstance(model_id, str) or not _MODEL.fullmatch(model_id):
        raise ValueError("Use a complete literal model identifier")
    if product.get("model", model_id) != model_id:
        raise ValueError("model/new_model disagree")
    tools = product.get("tool_order")
    if not isinstance(tools, (list, tuple)) or len(set(tools)) != len(tools):
        raise ValueError("tool_order must be a distinct ordered tool list")
    if any(
        not isinstance(tool, str) or not _TOOL.fullmatch(tool) or tool in (SEP, END, EMPTY)
        for tool in tools
    ):
        raise ValueError("Use complete real tool identifiers; no empty/structural action")
    if "tool_tokens" in product and set(product["tool_tokens"]) != set(tools):
        raise ValueError("Canonical tool_tokens disagree with tool_order")
    phrases = [("model", model_id, False, True), ("separator", SEP, True, False)]
    phrases += (
        [("tool", tool, True, True) for tool in tools]
        if tools
        else [("empty_action", EMPTY, True, True)]
    )
    phrases += [("end", END, True, True)]
    suffix, credited, segments = [], [], []
    encodings = {}
    for kind, phrase, leading_space, score in phrases:
        token_ids = list(scorer_module.encode_phrase(tokenizer, phrase, leading_space=leading_space))
        if not token_ids or any(type(token) is not int or token < 0 for token in token_ids):
            raise ValueError(f"Empty or malformed tokenization: {phrase}")
        key = (phrase, leading_space)
        token_key = tuple(token_ids)
        if token_key in encodings and encodings[token_key] != key:
            raise ValueError("Distinct complete identifiers collide after tokenization")
        encodings[token_key] = key
        begin = len(suffix)
        suffix.extend(token_ids)
        credited.extend([score] * len(token_ids))
        segments.append(
            {
                "kind": kind,
                "phrase": phrase,
                "leading_space": leading_space,
                "start": begin,
                "end": len(suffix),
                "credited": score,
                "token_ids": token_ids,
            }
        )
    if not credited[0] or sum(credited) != len(suffix) - len(segments[1]["token_ids"]):
        raise AssertionError("Only separator tokens may be excluded from the path score")
    return {
        "product_id": product_id,
        "model": model_id,
        "tool_order": list(tools),
        "suffix_ids": suffix,
        "credited_mask": credited,
        "segments": segments,
        "credited_token_count": sum(credited),
    }


def _cache_length(cache):
    length = getattr(cache, "get_seq_length", None)
    if callable(length):
        return int(length())
    if isinstance(cache, (tuple, list)) and cache and isinstance(cache[0], (tuple, list)) and cache[0]:
        return int(cache[0][0].shape[-2])
    return None


def _fork_cache(scorer_module, prefix_cache, batch_size):
    """The native helper needs an explicit fork for mutable batch-one caches."""
    if prefix_cache is None:
        raise ValueError("Original scorer did not return a reusable prefix KV cache")
    if batch_size == 1 and not isinstance(prefix_cache, (tuple, list)):
        to_legacy = getattr(prefix_cache, "to_legacy_cache", None)
        from_legacy = getattr(type(prefix_cache), "from_legacy_cache", None)
        if callable(to_legacy) and callable(from_legacy):
            result = from_legacy(to_legacy())
        else:
            result = copy.deepcopy(prefix_cache)
    else:
        result = scorer_module._repeat_past_key_values_for_batch(prefix_cache, batch_size)
    if result is prefix_cache and not isinstance(prefix_cache, (tuple, list)):
        raise AssertionError("A mutable prefix cache must not be shared across continuations")
    return result


def score_expanded_products(
    scorer_module,
    model,
    tokenizer,
    *,
    prompt_token_ids: Sequence[int],
    products: Sequence[Mapping],
    score_batch_size: int = 8,
) -> list[dict]:
    """Return input-order products with complete-path generator score aliases.

    Required product fields are product_id (or candidate_id), new_model (or
    model), and tool_order. Existing native generator score fields are replaced
    with scores for the new complete model/tool path. No old-model score is
    reused. Empty inputs return an empty list without a model forward.
    """
    import torch

    prompt = list(prompt_token_ids)
    if not prompt or any(type(token) is not int or token < 0 for token in prompt):
        raise ValueError("Provide the original nonempty integer prompt_token_ids")
    if type(score_batch_size) is not int or score_batch_size < 1:
        raise ValueError("score_batch_size must be a positive integer")
    encoded = [encode_product(scorer_module, tokenizer, product) for product in products]
    if not encoded:
        return []
    if len({item["product_id"] for item in encoded}) != len(encoded):
        raise ValueError("Product identifiers must be unique")
    semantic_by_tokens = {}
    for item in encoded:
        semantic = (item["model"], tuple(item["tool_order"]))
        tokens = tuple(item["suffix_ids"])
        if tokens in semantic_by_tokens and semantic_by_tokens[tokens] != semantic:
            raise ValueError("Different complete paths collide after tokenization")
        semantic_by_tokens[tokens] = semantic
    context_limit = int(model.config.max_position_embeddings)
    if any(len(prompt) + len(item["suffix_ids"]) > context_limit for item in encoded):
        raise ValueError(
            "Exact prompt plus complete path exceeds the checkpoint context window; no truncation allowed"
        )
    vocab_size = len(tokenizer)
    if max([*prompt, *(token for item in encoded for token in item["suffix_ids"])]) >= vocab_size:
        raise ValueError("Prompt or path token exceeds the checkpoint tokenizer vocabulary")
    device = model.device
    prefix_ids = torch.tensor([prompt], dtype=torch.long, device=device)
    prefix_mask = torch.ones_like(prefix_ids)
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", 0)
    pad = int(pad or 0)
    scored = []
    with torch.no_grad():
        # Reuse the native scorer's prefix forward and batch cache implementation.
        prefix_cache, next_logits = scorer_module._prefix_next_logits(model, prefix_ids, prefix_mask)
        base_cache_length = _cache_length(prefix_cache)
        if base_cache_length is not None and base_cache_length != len(prompt):
            raise AssertionError("Cached prompt length differs from the exact prompt prefix")
        first_logprobs = torch.log_softmax(next_logits, dim=-1)[0]
        for start in range(0, len(encoded), score_batch_size):
            batch = encoded[start : start + score_batch_size]
            batch_size = len(batch)
            first = torch.tensor(
                [item["suffix_ids"][0] for item in batch], dtype=torch.long, device=next_logits.device
            )
            totals = [
                float(value) for value in first_logprobs.index_select(0, first).detach().cpu().tolist()
            ]
            width = max(len(item["suffix_ids"]) - 1 for item in batch)
            if width:
                previous_ids = torch.full((batch_size, width), pad, device=device, dtype=torch.long)
                previous_mask = torch.zeros((batch_size, width), device=device, dtype=prefix_mask.dtype)
                targets = torch.zeros((batch_size, width), device=device, dtype=torch.long)
                credit = torch.zeros((batch_size, width), device=device, dtype=torch.bool)
                for row, item in enumerate(batch):
                    length = len(item["suffix_ids"]) - 1
                    previous_ids[row, :length] = torch.tensor(
                        item["suffix_ids"][:-1], device=device, dtype=torch.long
                    )
                    previous_mask[row, :length] = 1
                    targets[row, :length] = torch.tensor(
                        item["suffix_ids"][1:], device=device, dtype=torch.long
                    )
                    credit[row, :length] = torch.tensor(
                        item["credited_mask"][1:], device=device, dtype=torch.bool
                    )
                fork = _fork_cache(scorer_module, prefix_cache, batch_size)
                attention = torch.cat([prefix_mask.expand(batch_size, -1), previous_mask], dim=1)
                output = model(
                    input_ids=previous_ids,
                    attention_mask=attention,
                    past_key_values=fork,
                    use_cache=False,
                )
                selected = (
                    torch.log_softmax(output.logits, dim=-1)
                    .gather(-1, targets.unsqueeze(-1))
                    .squeeze(-1)
                )
                selected_cpu, credit_cpu = selected.detach().cpu(), credit.detach().cpu()
                for row in range(batch_size):
                    totals[row] += sum(
                        float(selected_cpu[row, position])
                        for position in range(width)
                        if bool(credit_cpu[row, position])
                    )
                if base_cache_length is not None and _cache_length(prefix_cache) != base_cache_length:
                    raise AssertionError("Continuation scoring mutated the shared original prefix cache")
                del output, selected, selected_cpu, credit_cpu, fork
            for offset, (item, total) in enumerate(zip(batch, totals)):
                count = item["credited_token_count"]
                mean = float(total) / count
                if not math.isfinite(total) or not math.isfinite(mean):
                    raise ValueError("A complete path received a nonfinite generator score")
                scored.append(
                    {
                        **dict(products[start + offset]),
                        "generator_logprob_sum": float(total),
                        "generator_logprob": float(total),
                        "generator_token_count": count,
                        "generator_average_logprob": mean,
                        "generator_avg_logprob": mean,
                        "seq_suffix_ids": item["suffix_ids"],
                        "seq_score_mask": item["credited_mask"],
                        "sequence_score_version": VERSION,
                        "sequence_score_prefix_sha256": _digest(prompt),
                        "sequence_score_included": "model + ordered tools (or native TOOL_EMPTY action) + SPECIAL_END; TOOL_SEP conditions only; no EOS/empty-proposal penalty",
                    }
                )
    if len(scored) != len(products):
        raise AssertionError("Complete path scoring dropped a product")
    return scored


def check_native_equivalence(
    scorer_module,
    model,
    tokenizer,
    *,
    prompt_token_ids,
    products,
    score_batch_size=8,
    average_atol=0.005,
):
    """Small caller-authorized TRAIN check against native sequential phrase scores.

    The explicit average tolerance accommodates bfloat16 differences between
    cached batched and native repeated-prefix kernels; counts and suffixes must
    match exactly. This helper never chooses or samples its own examples.
    """
    import torch

    scored = score_expanded_products(
        scorer_module,
        model,
        tokenizer,
        prompt_token_ids=prompt_token_ids,
        products=products,
        score_batch_size=score_batch_size,
    )
    prompt_ids = torch.tensor([list(prompt_token_ids)], dtype=torch.long, device=model.device)
    mask = torch.ones_like(prompt_ids)
    reports = []
    for product, got in zip(products, scored):
        item = encode_product(scorer_module, tokenizer, product)
        suffix, expected, count = [], 0.0, 0
        for segment in item["segments"]:
            if segment["credited"]:
                expected += float(
                    scorer_module._score_suffix_extension(
                        model,
                        prompt_ids=prompt_ids,
                        prompt_mask=mask,
                        suffix_ids=suffix,
                        extension_ids=segment["token_ids"],
                    )
                )
                count += len(segment["token_ids"])
            suffix += segment["token_ids"]
        if suffix != got["seq_suffix_ids"] or count != got["generator_token_count"]:
            raise AssertionError("Native and batched paths/counts differ")
        error = abs(expected / count - got["generator_average_logprob"])
        report = {
            "product_id": item["product_id"],
            "token_count": count,
            "native_sum_logprob": expected,
            "batched_sum_logprob": got["generator_logprob_sum"],
            "native_average_logprob": expected / count,
            "batched_average_logprob": got["generator_average_logprob"],
            "absolute_average_error": error,
            "average_atol": average_atol,
            "passed": error <= average_atol,
        }
        reports.append(report)
    if any(not report["passed"] for report in reports):
        raise AssertionError(json.dumps(reports))
    return reports


def cpu_fixture():
    """Dependency-free token/mask/cache-fork fixture; no checkpoint/model loaded."""

    class Tokenizer:
        def __init__(self):
            self.ids = {}

        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            if text not in self.ids:
                begin = 10 + 2 * len(self.ids)
                self.ids[text] = [begin, begin + 1]
            return self.ids[text]

    class Scorer:
        @staticmethod
        def encode_phrase(tokenizer, phrase, leading_space):
            return tokenizer.encode((" " if leading_space else "") + phrase, add_special_tokens=False)

        @staticmethod
        def _repeat_past_key_values_for_batch(cache, batch_size):
            cache = copy.deepcopy(cache)
            cache.batch = batch_size
            return cache

    class MutableCache:
        def __init__(self):
            self.values = [1, 2, 3]

    tokenizer = Tokenizer()
    product = {
        "product_id": "p1",
        "new_model": "<LLM_a>",
        "tool_order": ["<<tool_b>>", "<<tool_a>>"],
        "tool_tokens": ["<<tool_a>>", "<<tool_b>>"],
    }
    encoded = encode_product(Scorer, tokenizer, product)
    assert [segment["kind"] for segment in encoded["segments"]] == [
        "model",
        "separator",
        "tool",
        "tool",
        "end",
    ]
    assert [segment["leading_space"] for segment in encoded["segments"]] == [
        False,
        True,
        True,
        True,
        True,
    ]
    assert encoded["credited_mask"] == [True, True, False, False, True, True, True, True, True, True]
    assert encoded["credited_token_count"] == 8
    fake_logprobs = [-1.0] * len(encoded["suffix_ids"])
    fake_logprobs[2:4] = [-1000.0, -2000.0]
    assert sum(value for value, score in zip(fake_logprobs, encoded["credited_mask"]) if score) == -8.0
    assert encoded["segments"][-1]["phrase"] == END
    empty = encode_product(
        Scorer, tokenizer, {**product, "product_id": "empty", "tool_order": [], "tool_tokens": []}
    )
    assert [segment["kind"] for segment in empty["segments"]] == [
        "model",
        "separator",
        "empty_action",
        "end",
    ]
    assert empty["credited_token_count"] == 6
    assert empty["segments"][2]["phrase"] == EMPTY and empty["segments"][2]["credited"]
    for batch_size in (1, 2, 8):
        cache = MutableCache()
        fork = _fork_cache(Scorer, cache, batch_size)
        fork.values.append(4)
        assert cache.values == [1, 2, 3] and fork is not cache
    rejected = 0
    for changed in (
        {"new_model": "LLM_unwrapped"},
        {"tool_order": ["<<tool_a>>", "<<tool_a>>"]},
        {"tool_order": ["<TOOL_EMPTY>"]},
        {"model": "<LLM_other>"},
    ):
        try:
            encode_product(Scorer, tokenizer, {**product, **changed})
        except ValueError:
            rejected += 1
    assert rejected == 4
    return {
        "passed": True,
        "fixture": "tokenization/SEP mask/ordered tools/END/native EMPTY/cache fork/reject malformed paths",
        "model_forwards": 0,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-fixture", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(cpu_fixture()))
