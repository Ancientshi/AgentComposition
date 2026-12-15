"""Rebuild Figure 2 statistics and the available fixed-pool rows of Table 4."""

import csv
from collections import Counter, defaultdict
from bisect import bisect_right
from itertools import combinations
from math import exp, log2
from pathlib import Path
from statistics import correlation, fmean

RANKERS = {
    "A": ("Generator", "generator_score"),
    "B": ("Stage 1", "stage1_logit"),
    "C": ("Stage 2", "stage2_logit"),
    "D": ("Stage 1+2", "stage12_logit"),
    "E": ("Stage 1+2+3", "stage123_logit"),
    "F": ("Critic-guided search", None),
}
WEIGHTS = [1 / log2(rank + 1) for rank in range(1, 11)]


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def judge_score(row):
    parts = [float(row[key]) for key in ("completion", "correctness", "constraints")]
    if any(not 0 <= x <= cap for x, cap in zip(parts, (4, 4, 2))) or sum(parts) != float(row["score"]):
        raise ValueError(f"Invalid judge score for {row['query_id']}")
    return sum(parts)


def read_test_pools(path):
    groups = defaultdict(list)
    for row in read(path):
        row["score"] = judge_score(row)
        groups[row["query_id"]].append(row)
    splits = Counter()
    test = {}
    for query, rows in groups.items():
        split = rows[0]["split"]
        if (
            any(r["split"] != split for r in rows)
            or sorted(int(r["initial_rank"]) for r in rows) != list(range(1, 11))
            or len({r["candidate_id"] for r in rows}) != 10
        ):
            raise ValueError(f"Invalid execution pool for {query}")
        splits[split] += 1
        if split == "test":
            test[query] = rows
    if splits != {"train": 200, "validation": 106, "test": 200}:
        raise ValueError(f"Unexpected AgentSelect-Exec split counts {splits}")
    return test


def ordered(rows, field):
    # Anonymous IDs retain the original ordering used to break exact score ties.
    return sorted(rows, key=lambda r: (-float(r[field]), r["candidate_id"]))


def top1_summary(path, pools):
    """Panels a–b use fresh runs. Reference scores use sampled proxy backbones."""
    groups = defaultdict(list)
    for row in read(path):
        row["score"] = judge_score(row)
        method, query = row["method"], row["query_id"]
        if row["status"] == "invalid_top1_zero":
            if row["candidate_id"] or row["score"] != 0:
                raise ValueError(f"Invalid selection for {query}")
        elif row["status"] != "scored" or not row["candidate_id"]:
            raise ValueError(f"Missing execution for {query}")
        field = RANKERS.get(method, (None, None))[1]
        if field and ordered(pools[query], field)[0]["candidate_id"] != row["candidate_id"]:
            raise ValueError(f"Selected configuration differs from {method} ranking for {query}")
        groups[method].append(row)

    results = []
    for method in (*RANKERS, "Bundle-Ret", "RAG-Qwen3.8-27B"):
        rows = groups[method]
        if len(rows) != len(pools) or {r["query_id"] for r in rows} != pools.keys():
            raise ValueError(f"Expected one Top-1 result per query for {method}")
        scores = [r["score"] for r in rows]
        result = {
            "panel_id": method if method in RANKERS else "",
            "method": RANKERS[method][0] if method in RANKERS else method,
            "queries": len(rows),
            "invalid_zero": sum(r["status"] == "invalid_top1_zero" for r in rows),
            "top1_score": f"{fmean(scores):.4f}",
        }
        for key, column in [("rdcr10_pct", "RDCR@10_pct"), ("rdcp10_pct", "RDCP@10_pct")]:
            result[column] = f"{fmean(float(r[key]) for r in rows):.4f}" if method in RANKERS else ""
        for low, high in [(0, 5), (5, 7), (7, 9), (9, 11)]:
            column = f"score_{low}_to_lt{high}_pct" if low < 9 else "score_ge9_pct"
            result[column] = f"{100 * fmean(low <= s < high for s in scores):.1f}"
        results.append(result)
    return results


def midranks(values):
    ranks = defaultdict(list)
    for i, value in enumerate(sorted(values), 1):
        ranks[value].append(i)
    return [fmean(ranks[v]) for v in values]


def ranking_summary(pools):
    """Panels c–e use recorded scores, excluding judge ties and giving predictor ties half credit."""
    results = []
    for method in ("A", "D", "E"):
        name, field = RANKERS[method]
        by_rank = [[] for _ in range(10)]
        bands = ("0.5_to_lt2", "2_to_lt4", "4_to_lt6", "ge6")
        gaps = {band: [] for band in ("all", *bands)}
        predictions, scores, spearman = [], [], []
        for rows in pools.values():
            ranked = ordered(rows, field)
            pred = [float(x[field]) for x in ranked]
            actual = [x["score"] for x in ranked]
            for column, score in zip(by_rank, actual):
                column.append(score)
            if len(set(pred)) > 1 and len(set(actual)) > 1:
                spearman.append(correlation(midranks(pred), midranks(actual)))
            if method == "E":
                predictions.extend(10 / (1 + exp(-s)) for s in pred)
                scores.extend(actual)
            for i, j in combinations(range(10), 2):
                gap = abs(actual[i] - actual[j])
                if not gap:
                    continue
                credit = 0.5 if pred[i] == pred[j] else int(actual[i] > actual[j])
                band = bands[bisect_right((2, 4, 6), gap)]
                gaps["all"].append(credit)
                gaps[band].append(credit)
        result = {"panel_id": method, "method": name, "queries": len(pools)}
        for rank, column in enumerate(by_rank, 1):
            result[f"rank_{rank}"] = f"{fmean(column):.4f}"
        result["oracle_score"] = f"{fmean(max(r['score'] for r in g) for g in pools.values()):.4f}"
        result["spearman_queries"] = len(spearman)
        result["mean_spearman"] = f"{fmean(spearman):.4f}"
        result["stage3_pooled_pearson"] = (
            f"{correlation(predictions, scores):.4f}" if predictions else ""
        )
        for band, credits in gaps.items():
            result[f"pairs_{band}"] = len(credits)
            result[f"agreement_{band}_pct"] = f"{100 * fmean(credits):.1f}"
        results.append(result)
    return results


def transfer_summary(path):
    """Table 4. Only the three rankers without target training have matching pool records."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in read(path):
        row["count"] = int(row["resource_count"])
        row["reward"] = float(row["native_reward"])
        groups[row["dataset"]][row["query_id"]].append(row)

    results = []
    for dataset, n, width in [("BFCL", 44, 18), ("SWE-Skills-Bench", 230, 8)]:
        tasks = groups[dataset]
        if len(tasks) != n:
            raise ValueError(f"Unexpected task count for {dataset}")
        for pool in tasks.values():
            counts = Counter(x["count"] for x in pool)
            if (
                sorted(int(x["qwen_rank"]) for x in pool) != list(range(1, width + 1))
                or len({(x["stack_id"], x["count"]) for x in pool}) != width
                or (dataset == "BFCL" and (len(counts) != 1 or min(counts) < 1))
                or (dataset == "SWE-Skills-Bench" and counts != {0: 4, 1: 4})
                or any(not 0 <= x["reward"] <= 1 for x in pool)
            ):
                raise ValueError(f"Invalid {dataset} candidate pool")
            best = max(x["reward"] for x in pool)
            refs = [x for x in pool if x["reward"] == best]
            # All BFCL candidates share the task's full function menu. Each SWE
            # candidate has either the task's single designated skill or none.
            for x in pool:
                hits = [
                    min(x["count"], ref["count"]) + (x["stack_id"] == ref["stack_id"]) for ref in refs
                ]
                x["recall"] = max(h / (1 + ref["count"]) for h, ref in zip(hits, refs))
                x["precision"] = max(hits) / (1 + x["count"])
        for method, field in [
            ("RAG-Qwen3.8-27B", "qwen_rank"),
            ("Generator Rank", "generator_score"),
            ("Critic Rank", "critic_logit"),
        ]:
            ranked = [
                sorted(pool, key=lambda x: float(x[field]), reverse=field != "qwen_rank")
                for pool in tasks.values()
            ]
            result = {
                "dataset": dataset,
                "method": method,
                "target_training": "no",
                "queries": n,
                "top1_pct": f"{100 * fmean(r[0]['reward'] for r in ranked):.2f}",
            }
            for column, metric in [("RDCR@10_pct", "recall"), ("RDCP@10_pct", "precision")]:
                # The full ten-rank denominator also applies to eight-candidate SWE pools.
                totals = [sum(w * x[metric] for w, x in zip(WEIGHTS, r)) for r in ranked]
                result[column] = f"{100 * fmean(totals) / sum(WEIGHTS):.2f}"
            results.append(result)
    return results


def build(records: Path, results: Path):
    results.mkdir(parents=True, exist_ok=True)
    pools = read_test_pools(records / "figure02_pool.csv")
    write(results / "figure02_top1.csv", top1_summary(records / "figure02_top1.csv", pools))
    write(results / "figure02_ranking.csv", ranking_summary(pools))
    write(results / "table04_transfer.csv", transfer_summary(records / "table04_transfer.csv"))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build(root / "records", root / "results")
