"""Shared input renderer and beam settings for the transfer runs."""

import importlib.util
import sys

SEARCH_SETTINGS = {
    "tool_sep_token": "<TOOL_SEP>",
    "end_token": "<SPECIAL_END>",
    "tool_empty_token": "<TOOL_EMPTY>",
    "min_tools": 1,
    "max_tools": 6,
    "llm_branch_factor": 4,
    "tool_branch_factor": 5,
    "retain_ratio": 0.4,
    "min_beam_size": 1,
    "max_beam_size": 2,
    "num_results": 10,
    "complete_pool_size": 50,
    "search_score_mode": "hybrid",
    "critic_weight": 0.5,
    "generator_weight": 0.15,
    "length_penalty": 0.1,
    "empty_penalty": 10.0,
    "dedup_tool_sets": True,
    "phrase_max_steps": 256,
    "phrase_score_batch_size": 8,
    "progress": True,
    "progress_topn": 3,
    "progress_parent_interval": 5,
}


def import_scorer(path):
    name = "skillcraft_original_sft_scorer"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_input(row, renderer, tokenizer, budget):
    models = [item["token"] for item in row["models"]]
    tools = [item["token"] for item in row["tools"]]
    descriptions = {item["token"]: item["description"] for item in row["models"] + row["tools"]}
    if not models or len(descriptions) != len(models) + len(tools):
        raise ValueError("Expected distinct model and tool identifiers")
    parsed = models, tools, [], descriptions, {}, {}
    for tool_budget, model_budget in ((32, 48), (24, 40), (16, 32), (8, 16), (0, 0)):
        context = renderer.render(parsed, tokenizer, tool_budget, model_budget)
        prompt = renderer.prompt_text(context, row["query"])
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        if len(ids) <= budget:
            return context, ids, models, tools
    raise ValueError(f"External task and inventory exceed V10 prompt budget: {row['task_id']}")
