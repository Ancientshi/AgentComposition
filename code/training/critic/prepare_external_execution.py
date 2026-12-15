"""Normalize public verifier-scored agent trials for critic training."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml


SKILLSBENCH_CODE = "27738384b1df694ea2ae466e416f476e94d8fab9"
SKILLSBENCH_RESULTS = "f104580363a9642563593c475620196ecd36687d"
SKILLSBENCH_REPO = "benchflow-ai/skillsbench"
SKILLSBENCH_BOARD = "benchflow/skillsbench-leaderboard"
SKILLSBENCH_MODELS = {
    "gemini-3.5-flash": "Google Gemini 3.5 Flash",
    "minimax-m3": "MiniMax M3",
    "opus-4.8": "Anthropic Claude Opus 4.8",
}
SWE_SKILLS_CODE = "4d3450d9216a590a8726fcb3604b5143daca776b"
SWE_SKILLS_REPO = "ControllableModel/SWE-Skills-Bench"
SWE_SKILLS_MODELS = {
    "claude__haiku-4-5": ("Claude Code", "claude-haiku-4-5", "Anthropic Claude Haiku 4.5"),
    "claude__Kimi-K2.6": ("Claude Code", "kimi-k2.6", "Moonshot AI Kimi K2.6"),
    "codex__gpt-5.4-mini": ("Codex", "gpt-5.4-mini", "OpenAI GPT-5.4 mini"),
    "codex__Kimi-K2.6": ("Codex", "kimi-k2.6", "Moonshot AI Kimi K2.6"),
}
BFCL_DATA_CODE = "023218c807d73c3684cdb354efd426a52ea4f159"
BFCL_RESULT_CODE = "cadd76a8dc62984e7bf15ecaf358f070bae745cc"
BFCL_GRADER_CODE = "e8c9c5a9ef15e60d9ea725f578c4b4959f0fb37b"
BFCL_DATA_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_RESULT_REPO = "HuanzhiMao/BFCL-Result"
BFCL_EXEC_CATEGORIES = (
    "executable_simple",
    "executable_multiple_function",
    "executable_parallel_function",
    "executable_parallel_multiple_function",
)


def download_file(url, path):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                request = Request(url, headers={"User-Agent": "AgentComposition-Execution-Data"})
                with urlopen(request, timeout=30) as response:
                    content = response.read()
                break
            except (HTTPError, URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        staging = path.with_suffix(path.suffix + ".download")
        staging.write_bytes(content)
        staging.replace(path)


def download(url, path):
    download_file(url, path)
    return path.read_text(encoding="utf-8-sig")


def read_jsonl(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def markdown_metadata(text):
    lines = text.lstrip("\ufeff").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text.strip()
    delimiter = lines.index("---", 1)
    metadata = yaml.safe_load("\n".join(lines[1:delimiter])) or {}
    return metadata, "\n".join(lines[delimiter + 1 :]).strip()


def skill_profile(text, slug):
    metadata, body = markdown_metadata(text)
    description = metadata.get("description")
    if not isinstance(description, str) or not description.strip():
        paragraphs = [line.strip() for line in body.splitlines() if line.strip()]
        description = next((line for line in paragraphs if not line.startswith("#")), slug)
    return {"name": str(metadata.get("name") or slug), "description": description.strip()}


def write_jsonl(path, rows):
    staging = path.with_suffix(".tmp")
    with staging.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    staging.replace(path)


def prepare_skillsbench(cache, output_dir, excluded_tasks):
    cache = cache / f"skillsbench-{SKILLSBENCH_CODE[:12]}-{SKILLSBENCH_RESULTS[:12]}"
    board_base = f"https://huggingface.co/datasets/{SKILLSBENCH_BOARD}/resolve/{SKILLSBENCH_RESULTS}"
    result_url = f"{board_base}/analysis/skillsbench/v1.1/official-selected/selected_runs.jsonl"
    result_path = cache / "selected_runs.jsonl"
    trials = read_jsonl(download(result_url, result_path))
    code_base = f"https://raw.githubusercontent.com/{SKILLSBENCH_REPO}/{SKILLSBENCH_CODE}"
    tree_url = (
        f"https://api.github.com/repos/{SKILLSBENCH_REPO}/git/trees/{SKILLSBENCH_CODE}?recursive=1"
    )
    tree = json.loads(download(tree_url, cache / "source_tree.json"))
    if tree.get("truncated") or tree.get("sha") != SKILLSBENCH_CODE:
        raise ValueError("Could not verify the complete pinned SkillsBench task tree")

    official_tasks = {row["task"] for row in trials}
    eligible_tasks = official_tasks - excluded_tasks
    task_path_pattern = re.compile(r"tasks/([^/]+)/task\.md")
    skill_path_pattern = re.compile(r"tasks/([^/]+)/environment/skills/([^/]+)/SKILL\.md")
    files = []
    for entry in tree["tree"]:
        path = entry["path"]
        match = task_path_pattern.fullmatch(path) or skill_path_pattern.fullmatch(path)
        if match and match[1] in eligible_tasks:
            files.append((path, match.groups()))

    tasks = {}
    skills = defaultdict(list)
    with ThreadPoolExecutor(max_workers=12) as executor:
        contents = executor.map(lambda file: download(f"{code_base}/{file[0]}", cache / file[0]), files)
        for (path, groups), content in zip(files, contents, strict=True):
            if len(groups) == 1:
                metadata, query = markdown_metadata(content)
                if not query:
                    raise ValueError(f"Missing task description in {path}")
                tasks[groups[0]] = (query, metadata["metadata"]["category"])
            else:
                skills[groups[0]].append(skill_profile(content, groups[1]))
    if set(tasks) != eligible_tasks:
        raise ValueError(f"Missing official task descriptions: {sorted(eligible_tasks - set(tasks))}")

    rows = []
    omitted = Counter()
    for trial in trials:
        task = trial["task"]
        if task in excluded_tasks:
            omitted["project_eval_task"] += 1
            continue
        if trial["timeout"] or trial["strict_overlay"] or trial["audit_action"] != "keep":
            omitted[
                trial["audit_verdict"]
                if trial["audit_action"] != "keep"
                else "strict_overlay_or_timeout"
            ] += 1
            continue
        if trial["audit_verdict"] not in {"pass", "model_capability_failure"}:
            raise ValueError(f"Unexpected audit verdict: {trial['audit_verdict']}")
        if trial["mode"] not in {"with", "without"} or not trial["agent_group"].startswith("openhands-"):
            raise ValueError(f"Unexpected SkillsBench configuration: {trial['agent_group']}")
        query, domain = tasks[task]
        with_skills = trial["mode"] == "with"
        available_skills = skills[task] if with_skills else []
        if with_skills and not available_skills:
            raise ValueError(f"No matching skill artifacts for {task}")
        reward = float(trial["reward"])
        if not 0 <= reward <= 1:
            raise ValueError(f"Invalid verifier reward: {reward}")
        model = trial["model"]
        rows.append(
            {
                "source": "SkillsBench-v1.1",
                "domain": domain,
                "task_id": task,
                "split_group": task,
                "query": query,
                "model": model,
                "model_description": f"{SKILLSBENCH_MODELS[model]} language model",
                "harness": "OpenHands",
                "tools": [],
                "skills": available_skills,
                "reward": reward,
                "passed": trial["passed"],
                "trial_id": trial["trial_id"],
                "condition": "with-skills" if with_skills else "no-skills",
                "grader_type": "native_verifier",
                "evidence_url": f"{board_base}/{trial['canonical_files']['result.json']}",
            }
        )

    output_path = output_dir / "skillsbench.jsonl"
    write_jsonl(output_path, rows)
    report = {
        "result_url": result_url,
        "results_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "source_revision": SKILLSBENCH_CODE,
        "results_revision": SKILLSBENCH_RESULTS,
        "records": len(rows),
        "tasks": len({row["task_id"] for row in rows}),
        "records_by_domain": dict(Counter(row["domain"] for row in rows)),
        "records_by_model": dict(Counter(row["model"] for row in rows)),
        "records_by_condition": dict(Counter(row["condition"] for row in rows)),
        "excluded_project_tasks": sorted(official_tasks & excluded_tasks),
        "requested_exclusions_outside_roster": sorted(excluded_tasks - official_tasks),
        "omitted_rows": dict(omitted),
        "tools_note": "OpenHands built-ins are constant and not enumerated in the trial ledger. skills lists the assigned benchmark artifacts.",
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    (output_dir / "skillsbench_manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def prepare_swe_skillsbench(cache, output_dir):
    cache = cache / f"swe-skills-bench-{SWE_SKILLS_CODE[:12]}"
    archive_url = f"https://codeload.github.com/{SWE_SKILLS_REPO}/tar.gz/{SWE_SKILLS_CODE}"
    archive_path = cache / "source.tar.gz"
    download_file(archive_url, archive_path)
    cells_path = "results/final_results/ALL_combined_cells.csv"
    benchmark_config_path = "config/benchmark_config.yaml"
    needed_patterns = (
        re.compile(r"tasks/batch[0-9]+/[^/]+\.md"),
        re.compile(r"skills/[^/]+/SKILL\.md"),
    )
    assets = {}
    archive_root = f"SWE-Skills-Bench-{SWE_SKILLS_CODE}/"
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.startswith(archive_root):
                continue
            path = member.name.removeprefix(archive_root)
            if path in {cells_path, benchmark_config_path} or any(
                pattern.fullmatch(path) for pattern in needed_patterns
            ):
                with archive.extractfile(member) as handle:
                    assets[path] = handle.read().decode("utf-8-sig")

    config = yaml.safe_load(assets[benchmark_config_path])
    config_by_skill = {entry["id"]: entry for entry in config["skills"]}
    cells = list(csv.DictReader(io.StringIO(assets[cells_path])))
    skill_ids = {cell["skill"] for cell in cells}
    skill_profiles = {
        skill: skill_profile(assets[f"skills/{skill}/SKILL.md"], skill) for skill in skill_ids
    }
    seen_cells = set()
    rows = []
    result_url = f"https://github.com/{SWE_SKILLS_REPO}/blob/{SWE_SKILLS_CODE}/{cells_path}"
    for cell in cells:
        stack = cell["harness_model"]
        harness, model, model_description = SWE_SKILLS_MODELS[stack]
        skill = cell["skill"]
        batch = cell["requirement_batch"]
        task_id = f"{skill}/{batch}"
        if (stack, task_id) in seen_cells:
            raise ValueError(f"Duplicate SWE-Skills-Bench configuration {stack} / {task_id}")
        seen_cells.add((stack, task_id))
        query = assets[f"tasks/{batch}/{skill}.md"].strip()
        if not query:
            raise ValueError(f"Empty requirement document for {task_id}")
        repo = config_by_skill[skill]["repo"].get("url")
        split_group = repo.lower().removesuffix(".git").rstrip("/") if repo else f"skill:{skill}"
        for condition, reward_column in (
            ("no-skills", "none_pass_rate"),
            ("with-skills", "one_pass_rate"),
        ):
            reward = float(cell[reward_column]) / 100
            if not 0 <= reward <= 1:
                raise ValueError(f"Invalid verifier reward: {reward}")
            rows.append(
                {
                    "source": "SWE-Skills-Bench-v2",
                    "domain": "software-engineering",
                    "task_id": task_id,
                    "split_group": split_group,
                    "query": query,
                    "model": model,
                    "model_description": f"{model_description} language model",
                    "harness": harness,
                    "tools": [],
                    "skills": [skill_profiles[skill]] if condition == "with-skills" else [],
                    "reward": reward,
                    "passed": reward == 1,
                    "trial_id": f"{stack}/{task_id}/{condition}",
                    "condition": condition,
                    "grader_type": "native_verifier",
                    "evidence_url": result_url,
                }
            )

    output_path = output_dir / "swe_skillsbench.jsonl"
    write_jsonl(output_path, rows)
    report = {
        "result_url": result_url,
        "results_sha256": hashlib.sha256(assets[cells_path].encode()).hexdigest(),
        "source_revision": SWE_SKILLS_CODE,
        "records": len(rows),
        "matched_pairs": len(cells),
        "tasks": len({row["task_id"] for row in rows}),
        "split_groups": len({row["split_group"] for row in rows}),
        "skills": len(skill_ids),
        "records_by_stack": dict(Counter(cell["harness_model"] for cell in cells for _ in range(2))),
        "reward_note": "Published hidden-test pass fraction. passed denotes full reward rather than a published binary threshold.",
        "tools_note": "Harness built-ins are not enumerated. Each with-skills trial explicitly invoked its assigned skill.",
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    (output_dir / "swe_skillsbench_manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def prepare_bfcl_executable(cache, output_dir):
    cache = cache / f"bfcl-{BFCL_DATA_CODE[:12]}-{BFCL_RESULT_CODE[:12]}"
    archive_date = "2024-08-11"
    dataset_base = f"https://huggingface.co/datasets/{BFCL_DATA_REPO}/resolve/{BFCL_DATA_CODE}"
    result_base = (
        f"https://raw.githubusercontent.com/{BFCL_RESULT_REPO}/{BFCL_RESULT_CODE}/{archive_date}"
    )
    models_url = f"https://api.github.com/repos/{BFCL_RESULT_REPO}/contents/{archive_date}/score?ref={BFCL_RESULT_CODE}"
    models = sorted(
        entry["name"]
        for entry in json.loads(download(models_url, cache / "score_models.json"))
        if entry["type"] == "dir" and entry["name"].endswith("-FC")
    )
    tasks_by_category = {}
    for category in BFCL_EXEC_CATEGORIES:
        filename = f"gorilla_openfunctions_v1_test_{category}.json"
        tasks = read_jsonl(download(f"{dataset_base}/{filename}", cache / filename))
        indexed = {task["id"]: task for task in tasks}
        if len(indexed) != len(tasks):
            raise ValueError(f"Duplicate BFCL task IDs in {category}")
        tasks_by_category[category] = indexed

    def prepare_cell(cell):
        archive_model, category = cell
        score_path = f"score/{archive_model}/{category}_score.json"
        result_path = f"result/{archive_model}/gorilla_openfunctions_v1_test_{category}_result.json"
        try:
            scores = read_jsonl(download(f"{result_base}/{score_path}", cache / score_path))
            raw_runs = read_jsonl(download(f"{result_base}/{result_path}", cache / result_path))
        except HTTPError as exc:
            if exc.code == 404:
                return [], {"model": archive_model, "category": category, "reason": "incomplete_archive"}
            raise
        tasks = tasks_by_category[category]
        run_ids = [run["id"] for run in raw_runs if "result" in run]
        if len(run_ids) != len(raw_runs) or len(run_ids) != len(tasks) or set(run_ids) != set(tasks):
            raise ValueError(f"Incomplete or duplicate BFCL raw runs: {archive_model} / {category}")
        summary, *failures = scores
        failed_ids = set()
        for failure in failures:
            # The score-file numeric ID is a one-based position. Use the stable
            # benchmark ID from the logged prompt and validate both references.
            position = failure["id"] - 1
            prompt = failure["prompt"]
            task_id = prompt["id"]
            task = tasks[task_id]
            if (
                not 0 <= position < len(run_ids)
                or run_ids[position] != task_id
                or task_id in failed_ids
                or failure["valid"] is not False
                or any(prompt[key] != task[key] for key in ("question", "function"))
            ):
                raise ValueError(f"Inconsistent BFCL failure evidence: {archive_model} / {task_id}")
            failed_ids.add(task_id)
        if summary["total_count"] != len(run_ids) or summary["correct_count"] != len(run_ids) - len(
            failed_ids
        ):
            raise ValueError(f"BFCL evaluator totals do not reconcile: {archive_model} / {category}")

        rows = []
        model = archive_model.removesuffix("-FC")
        for task_id in run_ids:
            task = tasks[task_id]
            query = task["question"]
            functions = task["function"]
            if isinstance(functions, dict):
                functions = [functions]
            if not 1 <= len(functions) <= 4 or not isinstance(query, str) or not query.strip():
                raise ValueError(f"Unsupported BFCL prompt or tool menu: {task_id}")
            tools = [{"name": tool["name"], "description": tool["description"]} for tool in functions]
            if any(not tool["name"].strip() or not tool["description"].strip() for tool in tools):
                raise ValueError(f"Missing BFCL tool name or description: {task_id}")
            passed = task_id not in failed_ids
            rows.append(
                {
                    "source": "BFCL-executable-v1",
                    "domain": "function-calling",
                    "task_id": task_id,
                    "split_group": task_id,
                    "query": query,
                    "model": model,
                    "model_description": f"{model.replace('_', '/')} language model",
                    "harness": "BFCL native function calling",
                    "tools": tools,
                    "skills": [],
                    "reward": float(passed),
                    "passed": passed,
                    "trial_id": f"{archive_model}/{task_id}",
                    "condition": category,
                    "grader_type": "native_verifier",
                    "evidence_url": f"https://github.com/{BFCL_RESULT_REPO}/blob/{BFCL_RESULT_CODE}/{archive_date}/{score_path}",
                }
            )
        return rows, None

    rows, omitted_cells = [], []
    with ThreadPoolExecutor(max_workers=12) as executor:
        for cell_rows, omitted in executor.map(
            prepare_cell, ((model, category) for model in models for category in BFCL_EXEC_CATEGORIES)
        ):
            rows.extend(cell_rows)
            if omitted:
                omitted_cells.append(omitted)
    if not rows:
        raise ValueError("No complete BFCL executable runs matched the pinned task data")

    output_path = output_dir / "bfcl_executable.jsonl"
    write_jsonl(output_path, rows)
    report = {
        "task_revision": BFCL_DATA_CODE,
        "results_revision": BFCL_RESULT_CODE,
        "grader_source_url": f"https://github.com/ShishirPatil/gorilla/blob/{BFCL_GRADER_CODE}/berkeley-function-call-leaderboard/eval_checker/eval_runner.py",
        "archive_date": archive_date,
        "records": len(rows),
        "tasks": len({row["task_id"] for row in rows}),
        "records_by_model": dict(Counter(row["model"] for row in rows)),
        "records_by_category": dict(Counter(row["condition"] for row in rows)),
        "passes": sum(row["passed"] for row in rows),
        "omitted_cells": omitted_cells,
        "scope": "Single-turn function calls, optionally multiple or parallel. Each query has the same available menu across models.",
        "reward_note": "All native model output IDs are required. The official evaluator logs every failure, and the complement must reconcile exactly to its published pass count. Non-parseable model calls count as failures under the original evaluator.",
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    (output_dir / "bfcl_executable_manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--exclude-skillsbench-queries", action="append", type=Path, default=[])
    parser.add_argument("--exclude-skillsbench-task", action="append", default=[])
    parser.add_argument(
        "--dataset",
        choices=("skillsbench", "swe-skills-bench", "bfcl-executable"),
        default="skillsbench",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset == "skillsbench":
        exclusions = set(args.exclude_skillsbench_task)
        for path in args.exclude_skillsbench_queries:
            exclusions.update(row["group_id"] for row in read_jsonl(path.read_text(encoding="utf-8")))
        report = prepare_skillsbench(args.cache_dir, args.output_dir, exclusions)
    elif args.dataset == "swe-skills-bench":
        report = prepare_swe_skillsbench(args.cache_dir, args.output_dir)
    else:
        report = prepare_bfcl_executable(args.cache_dir, args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
