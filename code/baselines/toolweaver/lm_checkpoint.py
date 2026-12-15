"""Preserve ToolGen memory while adding and saving ToolWeaver code adapters."""

from __future__ import annotations
import json
from pathlib import Path


def initialize_code_rows(model, catalog, codes, vocabulary, code_ids, new_tokens, *, memorized):
    """Only write newly appended rows; existing checkpoint rows stay untouched."""
    import torch

    groups = {token: [] for token in new_tokens}
    covered = []
    missing = []
    for tool, learned in zip(catalog, codes["tools"]):
        atomic = vocabulary.get(tool.get("atomic_token"))
        if atomic is None:
            missing.append(tool["canonical_id"])
            continue
        covered.append(atomic)
        for token in learned["code_tokens"]:
            if token in groups:
                groups[token].append(atomic)
    if memorized and not covered:
        raise ValueError("ToolGen memory has no atomic rows matching this catalog")
    input_weight = model.get_input_embeddings().weight
    output_weight = model.get_output_embeddings().weight
    weights = [input_weight]
    if output_weight.data_ptr() != input_weight.data_ptr():
        weights.append(output_weight)
    with torch.no_grad():
        for weight in weights:
            if memorized:
                source_ids = torch.tensor(covered, dtype=torch.long, device=weight.device)
                fallback = weight.index_select(0, source_ids).float().mean(0)
            for token in new_tokens:
                if memorized:
                    source = groups[token]
                    value = (
                        weight.index_select(
                            0, torch.tensor(source, dtype=torch.long, device=weight.device)
                        )
                        .float()
                        .mean(0)
                        if source
                        else fallback
                    )
                    weight[code_ids[token]].copy_(value.to(weight.dtype))
                else:
                    weight[code_ids[token]].normal_(mean=0.0, std=model.config.initializer_range)
    return {
        "method": "mean of memorized member-tool atomic rows; uncovered codes use catalog atomic mean"
        if memorized
        else "normal initialization for newly appended rows only",
        "catalog_tools": len(catalog),
        "covered_atomic_tools": len(covered),
        "missing_atomic_tools": len(missing),
        "missing_atomic_examples": missing[:5],
        "new_tw_tokens": len(new_tokens),
        "preserved_existing_tw_tokens": len(code_ids) - len(new_tokens),
        "member_initialized_tw_tokens": sum(bool(groups[token]) for token in new_tokens)
        if memorized
        else 0,
        "fallback_tw_tokens": sum(not groups[token] for token in new_tokens)
        if memorized
        else len(new_tokens),
        "existing_checkpoint_rows_reinitialized": 0,
    }


def load_causal_checkpoint(path, tokenizer, *, is_trainable=False, **load_kwargs):
    """Load full HF weights, or memory-base weights plus LoRA and TW-row state."""
    from transformers import AutoModelForCausalLM

    path = Path(path)
    adapter_path = path / "adapter_config.json"
    if not adapter_path.is_file():
        return AutoModelForCausalLM.from_pretrained(str(path), **load_kwargs)
    from peft import PeftModel

    adapter = json.loads(adapter_path.read_text())
    base = AutoModelForCausalLM.from_pretrained(adapter["base_model_name_or_path"], **load_kwargs)
    if base.get_input_embeddings().weight.shape[0] != len(tokenizer):
        base.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    # Both input and output TW rows are explicit adapter parameters. Loading
    # restores all of them; no catalog-memory row or existing token is reset.
    return PeftModel.from_pretrained(base, str(path), is_trainable=is_trainable, local_files_only=True)
