"""Check that each released CSV row links to exactly one execution or documented gap."""

import csv
import json
from collections import Counter
from pathlib import Path

FILES = (
    "table14_agentselect_online",
    "figure02_pool",
    "figure02_top1",
    "table12_skillsbench_online",
    "table13_skillsbench_official",
    "figure08_bundle",
)
STATUSES = ("recorded", "not_executed", "no_trace")
STEP_FIELDS = {"turn", "tool", "arguments", "mode", "output"}
MODES = {"llm_simulator", "native_execution", "native_counterpart", "budget", "validation"}


def verify(records: Path) -> list[dict]:
    """Match complete CSV rows as strings, preserving repeated rows and shared runs."""
    summaries = []
    seen = set()
    for stem in FILES:
        path = records / "traces" / f"{stem}.jsonl"
        with (records / f"{stem}.csv").open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            fields = reader.fieldnames
            if not fields or len(fields) != len(set(fields)):
                raise ValueError(f"{stem}.csv has a missing or duplicate column name")
            pending = Counter(tuple(row.values()) for row in reader)
        rows = sum(pending.values())
        counts = Counter()
        steps = 0
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                location = f"{path.name} line {line_number}"
                trace = json.loads(line)
                if not isinstance(trace, dict):
                    raise TypeError(f"{location} must contain an object")
                identity = trace.get("trace_id")
                if not isinstance(identity, str) or not identity.strip() or identity in seen:
                    raise ValueError(f"{location} has a missing or duplicate trace_id")
                seen.add(identity)
                status = trace.get("status")
                if status not in STATUSES:
                    raise ValueError(f"{location} has an invalid status")
                counts[status] += 1
                if not isinstance(trace.get("query"), str) or not trace["query"].strip():
                    raise ValueError(f"{location} has an empty query")
                if (
                    "backbone" not in trace
                    or not isinstance(trace["backbone"], (str, type(None)))
                    or not all(isinstance(trace.get(k), list) for k in ("tools", "skills", "steps"))
                ):
                    raise ValueError(f"{location} has invalid resource or step fields")
                previous = 0
                for step in trace["steps"]:
                    if not isinstance(step, dict) or not STEP_FIELDS.issubset(step):
                        raise ValueError(f"{location} has an incomplete tool step")
                    if step["mode"] not in MODES or step["turn"] < previous or not step["tool"]:
                        raise ValueError(f"{location} has an unknown mode, turn order or tool")
                    previous = step["turn"]
                if status != "recorded" and trace["steps"]:
                    raise ValueError(f"{location} reports events for an unavailable execution")
                steps += len(trace["steps"])
                links = trace.get("links")
                if not isinstance(links, list) or not links:
                    raise ValueError(f"{location} must link to at least one CSV row")
                for link in links:
                    if (
                        not isinstance(link, dict)
                        or link.keys() != set(fields)
                        or not all(isinstance(v, str) for v in link.values())
                    ):
                        raise ValueError(f"{location} must preserve all CSV fields as strings")
                    if stem == "table14_agentselect_online" and link.get("execution_id") != identity:
                        raise ValueError(f"{location} does not match its execution_id")
                    expected = "recorded"
                    if stem == "table13_skillsbench_official":
                        expected = "no_trace"
                    elif link.get("status") == "invalid_top1_zero":
                        expected = "not_executed"
                    if status != expected:
                        raise ValueError(f"{location} disagrees with the run status")
                    if status == "recorded":
                        for field in ("completion", "correctness", "constraints", "score"):
                            name = "total" if field == "score" else field
                            if field in link and float(link[field]) != trace["judge"].get(name):
                                raise ValueError(f"{location} has a mismatched {field} score")
                    key = tuple(link[name] for name in fields)
                    if pending[key] <= 0:
                        raise ValueError(f"{location} contains an unknown or repeated CSV row")
                    pending[key] -= 1
        remaining = sum(pending.values())
        if remaining:
            raise ValueError(f"{path.name} is missing {remaining} CSV rows")
        summaries.append(
            {
                "file": path.name,
                "rows": rows,
                "traces": sum(counts.values()),
                "recorded": counts["recorded"],
                "steps": steps,
                "not_executed": counts["not_executed"],
                "no_trace": counts["no_trace"],
            }
        )
    return summaries


def write_index(records: Path, dest: Path):
    """One row per trace with every associated method and the event order."""
    columns = [
        "source",
        "trace_id",
        "query_id",
        "candidate_id",
        "split",
        "method",
        "rank",
        "run",
        "status",
        "query",
        "backbone",
        "tools",
        "skills",
        "skills_enabled",
        "event_order",
        "simulated",
        "native",
        "validation",
        "budget",
        "termination",
        "score",
        "rewards",
    ]

    def cell(value):
        text = "" if value is None else str(value)
        if text.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + text
        return text

    with dest.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns)
        for stem in FILES:
            with (records / "traces" / f"{stem}.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    trace = json.loads(line)
                    links = trace["links"]
                    row = links[0]
                    methods = " | ".join(link.get("method", link.get("bundle", "")) for link in links)
                    steps = trace["steps"]
                    modes = Counter(step["mode"] for step in steps)
                    rewards = [row[k] for k in ("reward_1", "reward_2", "reward_3") if row.get(k)]
                    counts = [
                        modes["llm_simulator"],
                        modes["native_execution"] + modes["native_counterpart"],
                        modes["validation"],
                        modes["budget"],
                    ]
                    cells = [
                        stem,
                        trace["trace_id"],
                        row.get("query_id", row.get("task")),
                        row.get("candidate_id"),
                        row.get("split"),
                        methods,
                        row.get("rank", row.get("initial_rank")),
                        row.get("run"),
                        trace["status"],
                        trace["query"],
                        trace["backbone"],
                        " | ".join(trace["tools"]),
                        " | ".join(trace["skills"]),
                        row.get("skills_enabled"),
                        " → ".join(s["tool"] for s in steps),
                        *(map(str, counts) if trace["status"] == "recorded" else [""] * 4),
                        trace.get("termination"),
                        row.get("score", trace.get("judge", {}).get("total")),
                        " | ".join(rewards),
                    ]
                    writer.writerow(map(cell, cells))


if __name__ == "__main__":
    for result in verify(Path(__file__).resolve().parents[1] / "records"):
        print(json.dumps(result))
