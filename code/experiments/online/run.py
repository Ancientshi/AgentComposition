"""Run frozen AgentComposition configurations with the online executor."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import importlib
import json
import os
import random
import sys

from settings import ASSETS, JUDGE, PACKAGE, REASONING_EFFORT

ENGINES = {
    "agentselect_top10": "agentselect",
    "agentselect_baselines": "agentselect",
    "skillsbench_top1": "skillsbench",
    "skillsbench_fixed": "fixed_core",
}


def load_panel(panel):
    os.environ["E2E_PANEL"] = panel
    sys.path.insert(0, str(PACKAGE / "engines"))
    engine = importlib.import_module(ENGINES[panel])
    inputs = PACKAGE / "inputs" / panel
    queries = {q["sample_id"]: q for q in json.loads((inputs / "queries.json").read_text())}
    jobs = json.loads((inputs / "jobs.json").read_text())
    if panel == "skillsbench_fixed":
        from fixed_control import configure

        configure(engine)
    return engine, queries, jobs


def check_inputs(engine, queries, jobs):
    seen = set()
    for job in jobs:
        q = queries[job["sample_id"]]
        config = job["configuration"]
        identity = (q["sample_id"], config["recommendation_rank"])
        if identity in seen or config["llm"] not in engine.MODELS:
            raise ValueError(f"Duplicate trial or unknown model at {identity}")
        seen.add(identity)
        for token in config["tools"]:
            component = engine.COMPONENTS[token]
            if q["dataset"] == "SkillsBench" and component["kind"] == "skill":
                path = ASSETS / component["source_directory"] / "SKILL.md"
                if not path.is_file():
                    raise FileNotFoundError(path)
        if q["dataset"] == "SkillsBench":
            task = ASSETS / "upstream" / "tasks" / q["task_id"]
            if not (task / "verifier" / "test_outputs.py").is_file():
                raise FileNotFoundError(task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=ENGINES)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--check", action="store_true", help="Validate inputs offline (default)")
    choice.add_argument("--execute", action="store_true", help="Run jobs using configured services")
    parser.add_argument("--task", help="Filter by task_id or sample_id")
    parser.add_argument("--rank", type=int, help="Rank or frozen trial slot within a query")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    args.check = not args.execute
    for name in ("queries.json", "jobs.json", "inventory.json"):
        if not (PACKAGE / "inputs" / args.panel / name).is_file():
            parser.error(f"Supply inputs/{args.panel}/{name} in experiments/online/")
    engine, queries, jobs = load_panel(args.panel)
    check_inputs(engine, queries, jobs)
    jobs = [
        job
        for job in jobs
        if (args.task is None or args.task in {job["sample_id"], queries[job["sample_id"]]["task_id"]})
        and (args.rank is None or args.rank == job["configuration"]["recommendation_rank"])
    ]
    if not jobs:
        parser.error("No frozen configuration matches these filters")
    random.Random(42).shuffle(jobs)
    if args.limit is not None:
        jobs = jobs[: args.limit]
    print(
        json.dumps(
            {
                "panel": args.panel,
                "trials": len(jobs),
                "queries": len({j["sample_id"] for j in jobs}),
                "judge": JUDGE,
                "reasoning_effort": REASONING_EFFORT,
                "check_only": args.check,
            }
        ),
        flush=True,
    )
    if args.check:
        return
    engine.ROOT.mkdir(parents=True, exist_ok=True)

    def run_job(job):
        q = queries[job["sample_id"]]
        config = job["configuration"]
        record = engine.execute(q, config)
        judgment = engine.judge(record)
        result = {
            "sample_id": q["sample_id"],
            "rank_or_slot": config["recommendation_rank"],
            "backbone": record["backbone"],
            "quality": judgment["total"],
        }
        if record.get("verifier") is not None:
            result["verifier_exit_code"] = record["verifier"]["exit_code"]
        return result

    with (engine.ROOT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(run_job, jobs):
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
