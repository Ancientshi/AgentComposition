"""Recompute online execution and official-run ranking metrics for Appendix M."""

import csv
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import correlation, fmean


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def interval(values):
    """Fresh 95% percentile bootstrap over tasks, independent of the archived plot."""
    rng = Random(42)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(4000))
    return means[100], means[-101]


def check_scores(rows):
    for row in rows:
        parts = [float(row[k]) for k in ("completion", "correctness", "constraints")]
        if sum(parts) != float(row["score"]) or any(
            not 0 <= x <= limit for x, limit in zip(parts, (4, 4, 2))
        ):
            raise ValueError("Invalid 4/4/2 judge scores")


def tokens(rows):
    return sum(int(r["input_tokens"]) + int(r["output_tokens"]) for r in rows)


def recommended_configs(rows):
    """Separate the original runs, the dialogue rerun and the final CSV export.

    The travel-planning judge scores differ between the two underlying judgments
    and the summary export. Only the exported score column follows the latter.
    """
    check_scores(rows)
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    methods = ["Ours", "RAG-Qwen3.8-27B"]
    keys = {(r["task"], r["method"]) for r in rows if r["run"] == "original"}
    rerun = [r for r in rows if r["run"] == "rerun"]
    if len(tasks) != 5 or len(rows) != 11 or keys != {(t, m) for t in tasks for m in methods}:
        raise ValueError("Expected one recommended configuration per method and task")
    if [(r["task"], r["method"]) for r in rerun] != [("dialogue-parser", "Ours")]:
        raise ValueError("Expected one Ours dialogue-parser rerun")
    original = [r for r in rows if r["run"] == "original"]
    updated = [
        rerun[0] if r["task"] == "dialogue-parser" and r["method"] == "Ours" else r for r in original
    ]
    exported = [
        dict(r, correctness=r["summary_export_correctness"], score=r["summary_export_score"])
        for r in updated
    ]
    check_scores(exported)
    results = []
    for version, panel in [
        ("original", original),
        ("with_rerun", updated),
        ("summary_export", exported),
    ]:
        for task in tasks + ["All tasks"]:
            for method in methods:
                group = [r for r in panel if r["method"] == method and task in (r["task"], "All tasks")]
                passes = sum(int(r["verifier_pass"]) for r in group)
                results.append(
                    {
                        "basis": version,
                        "task": task,
                        "method": method,
                        "setting": "recommended",
                        "runs": len(group),
                        "passes": passes,
                        "pass_pct": round(100 * passes / len(group), 1),
                        "judge_mean": fmean(float(r["score"]) for r in group),
                        "tokens_k": round(tokens(group) / 1000),
                    }
                )
    return results


def midranks(values):
    """Average tied positions within a task for Spearman correlation."""
    return [1 + sum(y < x for y in values) + (values.count(x) - 1) / 2 for x in values]


def dcg3(rewards):
    return sum(x / math.log2(i + 2) for i, x in enumerate(rewards[:3]))


def ranking_metrics(tasks, ranker):
    top, ndcg, rho = [], [], []
    all_pairs, same, both = [], [], []
    for group in tasks.values():
        scores = [r[ranker] for r in group]
        rewards = [r["Oracle"] for r in group]
        best = max(scores)
        top.append(fmean(y for x, y in zip(scores, rewards) if x == best))
        ideal = dcg3(sorted(rewards, reverse=True))
        if ideal:
            # For nDCG, equal scores retain the official configuration order.
            order = sorted(range(len(group)), key=scores.__getitem__, reverse=True)
            ndcg.append(dcg3([rewards[i] for i in order]) / ideal)
        if len(set(scores)) > 1 and len(set(rewards)) > 1:
            rho.append(correlation(midranks(scores), midranks(rewards)))
        for i, j in combinations(range(len(group)), 2):
            if rewards[i] == rewards[j]:
                continue
            margin = (scores[i] - scores[j]) * (rewards[i] - rewards[j])
            credit = 0.5 if margin == 0 else int(margin > 0)
            all_pairs.append(credit)
            if group[i]["backbone"] == group[j]["backbone"]:
                same.append(credit)
            if min(rewards[i], rewards[j]) > 0:
                both.append(credit)

    lo, hi = interval(top)
    return {
        "ranker": ranker,
        "tasks": len(tasks),
        "top1_reward_pct": round(100 * fmean(top), 1),
        "bootstrap_low_pct": round(100 * lo, 1),
        "bootstrap_high_pct": round(100 * hi, 1),
        "ndcg_at_3_pct": "" if ranker == "Random" else round(100 * fmean(ndcg), 1),
        "all_pairs": len(all_pairs),
        "all_concordance_pct": round(100 * fmean(all_pairs), 1),
        "same_backbone_pairs": len(same),
        "same_concordance_pct": round(100 * fmean(same), 1),
        "both_succeed_pairs": len(both),
        "both_concordance_pct": round(100 * fmean(both), 1),
        "spearman": "" if ranker == "Oracle" else round(fmean(rho), 2) if rho else 0.0,
    }


def official_runs(rows):
    """Table 13 and Figure 6. Repeated trials are averaged per configuration."""
    train = defaultdict(list)
    test = defaultdict(list)
    seen = set()
    counts = {"train": 0, "test": 0}
    for r in rows:
        split, task, model = r["split"], r["task"], r["backbone"]
        key = (task, model, r["skills_enabled"])
        rewards = [float(r[k]) for k in ("reward_1", "reward_2", "reward_3") if r[k]]
        if key in seen or not rewards or any(not 0 <= v <= 1 for v in rewards):
            raise ValueError(f"Duplicate or invalid SkillsBench configuration {key}")
        seen.add(key)
        counts[split] += len(rewards)
        if split == "train":
            train[model].append(fmean(rewards))
        else:
            test[task].append(
                {
                    "backbone": model,
                    "Random": 0,
                    "Skill prior": int(r["skills_enabled"]),
                    "Stage 1+2 critic": float(r["critic_score"]),
                    "Oracle": fmean(rewards),
                }
            )
    if len(test) != 21 or sum(map(len, test.values())) != 93 or counts != {"train": 452, "test": 255}:
        raise ValueError("Unexpected official SkillsBench split or missing trials")
    priors = {model: fmean(rewards) for model, rewards in train.items()}
    for group in test.values():
        for r in group:
            r["Backbone prior"] = priors[r["backbone"]]
    return [
        ranking_metrics(test, name)
        for name in ("Random", "Backbone prior", "Skill prior", "Stage 1+2 critic", "Oracle")
    ]


def agentselect(rows):
    """Table 14. Keep the archived baseline labels and fee estimates."""
    check_scores(rows)
    queries = sorted({r["query_id"] for r in rows})
    methods = ("Bundle-Ret", "Kimi", "Ours")
    expected = {(q, m, k) for q in queries for m in methods for k in range(1, 11 if m == "Ours" else 2)}
    keys = {(r["query_id"], r["method"], int(r["rank"])) for r in rows}
    if len(queries) != 25 or keys != expected or len(keys) != len(rows):
        raise ValueError("Expected 25 queries with ten Ours ranks and two baseline results")
    results = []
    for method in methods:
        group = [r for r in rows if r["method"] == method and r["rank"] == "1"]
        costs = [float(r["estimated_cost_cny"]) for r in group if r["estimated_cost_cny"]]
        results.append(
            {
                "method": method,
                "queries": len(group),
                **{
                    key: round(fmean(float(r[key]) for r in group), 2)
                    for key in ("score", "completion", "correctness", "constraints")
                },
                "score_ge8_pct": round(100 * fmean(float(r["score"]) >= 8 for r in group)),
                "answers": sum(int(r["final_answer"]) for r in group),
                "mean_turns": fmean(int(r["turns"]) for r in group),
                "mean_seconds": round(fmean(float(r["elapsed_seconds"]) for r in group), 1),
                "tokens_k": round(tokens(group) / 1000, 1),
                "estimated_cost_cny": round(sum(costs), 2) if len(costs) == len(group) else "",
            }
        )
    return results


def rank_analysis(rows):
    """Figures 4c–d and 7. Bootstrap whole queries to retain paired ranks."""
    by_query = defaultdict(dict)
    for r in rows:
        if r["method"] == "Ours":
            by_query[r["query_id"]][int(r["rank"])] = float(r["score"])
    spans = [("rank", i, i) for i in range(1, 11)]
    spans.extend(("moving_mean", i, i + 2) for i in range(1, 9))
    spans.extend(("band", i, j) for i, j in ((1, 3), (4, 7), (8, 10), (1, 10)))
    summaries = []
    for label, first, last in spans:
        groups = [[r[i] for i in range(first, last + 1)] for r in by_query.values()]
        values = [s for group in groups for s in group]
        lo, hi = interval([fmean(group) for group in groups])
        summaries.append(
            {
                "group": label,
                "from_rank": first,
                "to_rank": last,
                "runs": len(values),
                "mean_score": round(fmean(values), 3),
                "bootstrap_low": round(lo, 3),
                "bootstrap_high": round(hi, 3),
                "score_ge8_pct": round(100 * fmean(v >= 8 for v in values), 1),
                "score_lt6_pct": round(100 * fmean(v < 6 for v in values), 1),
            }
        )
    pairs = []
    for query, scores in by_query.items():
        first = fmean(scores[i] for i in (1, 2, 3))
        last = fmean(scores[i] for i in (8, 9, 10))
        pairs.append(
            {
                "query_id": query,
                "mean_1_3": round(first, 4),
                "mean_8_10": round(last, 4),
                "difference": round(first - last, 4),
            }
        )
    return summaries, sorted(pairs, key=lambda r: r["difference"], reverse=True)


def build(records: Path, results: Path):
    results.mkdir(parents=True, exist_ok=True)
    for name, summarize in (
        ("table12_skillsbench_online.csv", recommended_configs),
        ("table13_skillsbench_official.csv", official_runs),
        ("table14_agentselect_online.csv", agentselect),
    ):
        rows = read(records / name)
        write(results / name, summarize(rows))
        if summarize is agentselect:
            ranks, pairs = rank_analysis(rows)
            write(results / "figure07_agentselect_ranks.csv", ranks)
            write(results / "figure07_agentselect_pairs.csv", pairs)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build(root / "records", root / "results")
