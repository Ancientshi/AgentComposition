"""Build the reference recovery tables from saved rankings and run summaries."""

import csv
import math
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import fmean

METRICS = (
    "ToolR@1",
    "Tool-Hit@10",
    "CompR@1",
    "CR-Hit@1",
    "CR-Hit@10",
    "CR-MRR@10",
    "RDCR@10",
    "RDCP@10",
)
WEIGHTS = [1 / math.log2(rank + 1) for rank in range(1, 11)]


def query_metrics(rows):
    """One reference per query. A hit allows extra tools in the prediction."""
    rows = sorted(rows, key=lambda r: int(r["rank"]))
    if [int(r["rank"]) for r in rows] != list(range(1, 11)):
        raise ValueError("Each query must contain ranks 1 through 10 exactly once")
    required = int(rows[0]["reference_tools"])
    recall, precision, tool_hits, hits = [], [], [], []
    for row in rows:
        predicted = int(row["predicted_tools"])
        matched = int(row["matched_tools"])
        backbone = int(row["backbone_match"])
        if (
            required < 1
            or int(row["reference_tools"]) != required
            or not 0 <= matched <= min(required, predicted)
            or backbone not in (0, 1)
        ):
            raise ValueError(f"Invalid overlap counts for {row['query_id']}")
        recall.append((matched + backbone) / (required + 1))
        precision.append((matched + backbone) / (predicted + 1))
        tool_hits.append(matched == required)
        hits.append(tool_hits[-1] and bool(backbone))

    def discounted(values):
        return sum(w * v for w, v in zip(WEIGHTS, values)) / sum(WEIGHTS)

    return {
        "ToolR@1": int(rows[0]["matched_tools"]) / required,
        "Tool-Hit@10": any(tool_hits),
        "CompR@1": recall[0],
        "CR-Hit@1": hits[0],
        "CR-Hit@10": any(hits),
        "CR-MRR@10": 1 / (hits.index(True) + 1) if any(hits) else 0,
        "RDCR@10": discounted(recall),
        "RDCP@10": discounted(precision),
    }


def critic_summary(path):
    """Keep the recorded fusion order. Raw critic scores alone do not define it.

    The archived ranker used 0.5 z(critic) + 0.15 z(mean log probability)
    - 0.1 tool count. Normalization was over the preselection candidate pool.
    """
    grouped = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            grouped[row["query_id"]].append(row)
    if len(grouped) != 629:
        raise ValueError(f"Expected 629 AgentSelect queries, found {len(grouped)}")
    scores = [query_metrics(rows) for rows in grouped.values()]
    return {
        "method": "Ours (with critic)",
        "queries": len(scores),
        "evidence": "fusion_ranks",
        **{k: 100 * fmean(s[k] for s in scores) for k in METRICS},
    }


def build(records: Path, results: Path):
    """Recompute the critic row and format the archived percentage summaries."""
    results.mkdir(parents=True, exist_ok=True)
    for filename in ("table02_agentselect.csv", "table03_skillsbench.csv"):
        with (records / filename).open(encoding="utf-8", newline="") as stream:
            rows = [dict(row, evidence="aggregate") for row in csv.DictReader(stream)]
        if filename == "table02_agentselect.csv":
            rows.append(critic_summary(records / "table02_critic_ranks.csv"))
        if len({row["method"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate method in {filename}")
        with (results / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, ("method", "queries", *METRICS, "evidence"), lineterminator="\n"
            )
            writer.writeheader()
            for row in rows:
                for metric in METRICS:
                    value = Decimal(str(row[metric]))
                    if not 0 <= value <= 100:
                        raise ValueError(f"Invalid percentage in {filename}, {metric}")
                    row[metric] = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                writer.writerow(row)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build(root / "records", root / "results")
