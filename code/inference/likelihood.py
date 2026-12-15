"""Independent complete-identifier likelihoods from one frozen model prefix.

The driver supplies the exact original prompt and fixed model identifier prefix.
All candidate continuations branch from those same tensors. No selected-tool
prefix, sequential tool generation, or reference set enters this function.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Sequence


def _fingerprint(tensor) -> str:
    return hashlib.sha256(
        json.dumps(tensor.detach().cpu().tolist(), separators=(",", ":")).encode()
    ).hexdigest()


def score_candidates(
    scorer_module,
    model,
    tokenizer,
    *,
    prefix_ids,
    prefix_mask,
    candidate_ids: Sequence[str],
    leading_space: bool = True,
    score_batch_size: int = 8,
    max_steps: int | None = None,
) -> dict:
    """Wrap existing full phrase scoring, returning every candidate in input order.

    Missing/truncated/colliding phrases are fatal instead of being silently
    omitted by the underlying ranker. Both sum and mean use all identifier
    tokens under the original unmasked autoregressive distribution.
    """
    candidates = list(candidate_ids)
    if (
        not candidates
        or len(set(candidates)) != len(candidates)
        or any(not isinstance(c, str) or not c for c in candidates)
    ):
        raise ValueError("Provide nonempty distinct candidate identifier strings")
    if score_batch_size < 1:
        raise ValueError("score_batch_size must be positive")
    if (
        prefix_ids.ndim != 2
        or prefix_ids.shape[0] != 1
        or tuple(prefix_ids.shape) != tuple(prefix_mask.shape)
        or prefix_ids.shape[1] < 1
    ):
        raise ValueError("Use one aligned nonempty fixed prefix and attention mask")
    if int(prefix_mask[0, -1]) != 1:
        raise ValueError("The fixed prefix cannot have trailing masked padding")
    encoded = {
        c: list(scorer_module.encode_phrase(tokenizer, c, leading_space=leading_space))
        for c in candidates
    }
    if any(not ids for ids in encoded.values()):
        raise ValueError("A candidate identifier tokenized to an empty sequence")
    if len({tuple(ids) for ids in encoded.values()}) != len(candidates):
        raise ValueError("Distinct identifiers collide after tokenization")
    needed_steps = max(map(len, encoded.values()))
    if max_steps is not None and max_steps < needed_steps:
        raise ValueError("max_steps would truncate/skip a complete candidate identifier")
    ids_before, mask_before = _fingerprint(prefix_ids), _fingerprint(prefix_mask)
    started = time.monotonic()
    rows = scorer_module.rank_phrases_full_score(
        model,
        tokenizer,
        prefix_ids=prefix_ids,
        prefix_mask=prefix_mask,
        candidate_phrases=candidates,
        leading_space=leading_space,
        top_k=len(candidates),
        max_steps=needed_steps if max_steps is None else max_steps,
        score_batch_size=score_batch_size,
    )
    if _fingerprint(prefix_ids) != ids_before or _fingerprint(prefix_mask) != mask_before:
        raise AssertionError("The scorer mutated the fixed prefix tensors")
    by_id = {}
    for candidate, token_ids, total, mean in rows:
        if candidate in by_id or candidate not in encoded or list(token_ids) != encoded[candidate]:
            raise AssertionError(
                "Scorer returned duplicate, unknown, or incompletely tokenized identifiers"
            )
        if (
            not math.isfinite(float(total))
            or not math.isfinite(float(mean))
            or not math.isclose(float(mean), float(total) / len(token_ids), rel_tol=1e-5, abs_tol=1e-4)
        ):
            raise AssertionError("Invalid complete identifier likelihood")
        by_id[candidate] = {
            "candidate_id": candidate,
            "token_ids": list(token_ids),
            "token_length": len(token_ids),
            "sum_logprob": float(total),
            "mean_logprob": float(mean),
        }
    if set(by_id) != set(candidates):
        raise AssertionError(f"Scorer omitted candidates: {sorted(set(candidates) - set(by_id))}")
    ordered = [by_id[c] for c in candidates]
    return {
        "candidate_ids": candidates,
        "mean_logprobs": [r["mean_logprob"] for r in ordered],
        "sum_logprobs": [r["sum_logprob"] for r in ordered],
        "token_lengths": [r["token_length"] for r in ordered],
        "rows": ordered,
        "prefix_ids_sha256": ids_before,
        "prefix_mask_sha256": mask_before,
        "prefix_tokens": int(prefix_mask.sum()),
        "identifier_tokens_scored": sum(r["token_length"] for r in ordered),
        "elapsed_sec": time.monotonic() - started,
        "leading_space": bool(leading_space),
        "conditioning_policy": "Every complete candidate branches independently from exactly the same fixed prefix; no selected tools appended",
        "score_distribution": "Original unmasked autoregressive token log probabilities",
    }
