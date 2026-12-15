"""Compare free and constrained single-path decoding for Table 10."""

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


OUTPUT = re.compile(r"(<LLM_[^<>]+>) <TOOL_SEP> ((?:<<[^<>]+>> )*|<TOOL_EMPTY> )<SPECIAL_END>")
TOKEN = re.compile(r"<LLM_[^<>]+>|<<[^<>]+>>")
FILE = "table10_validity.csv"


def decode(text, catalog):
    """Parse the generated text with the decoder's whitespace normalization."""
    if "<SPECIAL_END>" not in text:
        return "incomplete", None
    text = " ".join(text.strip().removesuffix("<|end_of_text|>").split())
    match = OUTPUT.fullmatch(text)
    if not match:
        return "malformed", None
    backbone, bundle = match.groups()
    # A separator followed directly by END decodes to an empty set. Count it separately.
    tools = frozenset(TOKEN.findall(bundle))
    if backbone not in catalog or not tools.issubset(catalog):
        return "unknown_name", None
    return "valid", (backbone, tools)


def paired_record(dataset, query_id, context, free_text, constrained_text):
    """Derive status and comparison flags without publishing prompts or model outputs."""
    catalog = set(TOKEN.findall(" ".join(context.split())))
    left, free = decode(free_text, catalog)
    right, constrained = decode(constrained_text, catalog)
    return {
        "dataset": dataset,
        "query_id": query_id,
        "free_status": left,
        "constrained_status": right,
        "free_empty_bundle": int(free is not None and not free[1]),
        "constrained_empty_bundle": int(constrained is not None and not constrained[1]),
        "backbone_match": int(free[0] == constrained[0]) if free and constrained else "",
        "tool_set_match": int(free[1] == constrained[1]) if free and constrained else "",
    }


def build(records: Path, results: Path):
    """Use all paired queries as the denominator, including malformed outputs."""
    panels = defaultdict(list)
    with (records / FILE).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if not 1 <= int(row["free_generated_tokens"]) <= 256:
                raise ValueError("Free decoding exceeded the token budget or produced no output")
            valid_pair = row["free_status"] == row["constrained_status"] == "valid"
            flags = {"0", "1"} if valid_pair else {""}
            if row["backbone_match"] not in flags or row["tool_set_match"] not in flags:
                raise ValueError("Expected match flags only for pairs of valid configurations")
            panels[row["dataset"]].append(row)
    summaries = []
    for dataset, n in (("AgentSelect", 629), ("SkillsBench", 78)):
        rows = panels[dataset]
        if len(rows) != n or len({r["query_id"] for r in rows}) != n:
            raise ValueError(f"Expected {n} distinct {dataset} pairs")
        same = sum(r["backbone_match"] == r["tool_set_match"] == "1" for r in rows)
        for mode in ("free", "constrained"):
            counts = Counter(r[f"{mode}_status"] for r in rows)
            labels = ("valid", "incomplete", "malformed", "unknown_name")
            if set(counts).difference(labels):
                raise ValueError(f"Unknown decoding status for {dataset}")
            summaries.append(
                {
                    "dataset": dataset,
                    "decoding": mode,
                    "queries": n,
                    **{f"{label}_pct": round(100 * counts[label] / n, 1) for label in labels},
                    "valid_empty_bundles": sum(int(r[f"{mode}_empty_bundle"]) for r in rows),
                    "same_config_pairs": same,
                    "same_config_pct": round(100 * same / n, 1),
                }
            )
    results.mkdir(parents=True, exist_ok=True)
    with (results / FILE).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build(root / "records", root / "results")
