"""Aggregate execution costs, loss histories and the four-arm bundle study."""

import csv
from pathlib import Path
from statistics import fmean


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, header, data):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(header.split())
        out.writerows(data)


def costs(records, results, pool):
    ledger = read(records / "table05_tokens.csv")
    (excluded,) = read(records / "table05_excluded.csv")

    def keys(items):
        return {(row["query_id"], row["initial_rank"]) for row in items}

    if len(ledger) != len(keys(ledger)) or keys(ledger) != keys(pool):
        raise ValueError("Token usage and the execution pool must have identical query/rank keys")
    data = []
    for scope, rows, n in (
        ("full_collection", ledger + [excluded], len(ledger) + int(excluded["excluded_runs"])),
        ("retained_split", ledger, len(ledger)),
    ):
        totals = [0, 0]
        for role in ("backbone", "simulator", "judge"):
            values = [
                sum(int(r[f"{role}_{direction}"]) for r in rows) for direction in ("input", "output")
            ]
            totals = [a + b for a, b in zip(totals, values)]
            data.append((scope, n, role, *values, sum(values)))
        data.append((scope, n, "total", *totals, sum(totals)))
    write(
        results / "table05_tokens.csv", "scope runs role input_tokens output_tokens total_tokens", data
    )


def training(records, results, pool):
    splits = []
    for split in ("train", "validation", "test"):
        rows = [r for r in pool if r["split"] == split]
        splits.append(
            (
                split,
                len({r["query_id"] for r in rows}),
                len(rows),
                f"{fmean(float(r['score']) for r in rows):.4f}",
            )
        )
    write(results / "table01_agentselect_exec.csv", "split queries configurations mean_score", splits)

    history = read(records / "stage3_training.csv")
    best = min(
        (r for r in history if int(r["epoch"]) > 0),
        key=lambda r: (float(r["validation_loss"]), int(r["epoch"])),
    )
    if [r for r in history if r["selected"] == "1"] != [best]:
        raise ValueError("Stage 3 validation checkpoint differs from the logged selection")
    write(
        results / "stage3_training.csv",
        "epoch validation_loss validation_top1 validation_pairwise_pct",
        [
            [
                best["epoch"],
                best["validation_loss"],
                best["validation_top1"],
                100 * float(best["validation_pairwise"]),
            ]
        ],
    )

    history = read(records / "figure03_learning.csv")
    series = []
    for method, comparison_step in (("Ours", 12), ("Llama", 40)):
        steps = {int(r["step"]): r for r in history if r["method"] == method}
        best_step = min(steps, key=lambda k: float(steps[k]["validation_loss"]))
        series.append(
            [
                method,
                steps[0]["validation_loss"],
                comparison_step,
                steps[comparison_step]["validation_loss"],
                best_step,
                steps[best_step]["validation_loss"],
            ]
        )
    write(
        results / "figure03_learning.csv",
        "method initial_validation_loss figure_step validation_loss_at_figure_step lowest_loss_step lowest_validation_loss",
        series,
    )


def build(records: Path, results: Path):
    results.mkdir(exist_ok=True, parents=True)
    pool = read(records / "figure02_pool.csv")
    costs(records, results, pool)
    training(records, results, pool)
    data = []
    for row in read(records / "figure08_bundle.csv"):
        judge = sum(float(row[k]) for k in ("completion", "correctness", "constraints"))
        data.append(("+".join(row["bundle"]), f"{float(row['critic_raw']):.2f}", judge))
    write(results / "figure08_bundle.csv", "bundle critic_logit judge_score", data)
