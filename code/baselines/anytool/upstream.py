"""Read pinned AnyTool prompts and schemas without importing its live services."""

from __future__ import annotations

import ast
import copy
import hashlib
from pathlib import Path
import subprocess


UPSTREAM_COMMIT = "6202212ce45329282cf812ae48427f8765cf164c"
SOURCE_FILES = (
    "anytool/prompt_template.py",
    "anytool/api_database_function.py",
    "anytool/verifier.py",
    "scripts/main.py",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assignment(path, name):
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            value = node.value
            # CATEGORY_AGENT_PROMPT applies a runtime leaf-count replacement.
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute):
                value = value.func.value
            return ast.literal_eval(value)
    raise ValueError(f"Pinned upstream assignment is missing: {path}, {name}")


def load_upstream(directory, leaf_tool_number=5):
    directory = Path(directory).resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(directory), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != UPSTREAM_COMMIT:
        raise ValueError(f"Expected AnyTool commit {UPSTREAM_COMMIT}, found {commit}")
    dirty = subprocess.check_output(
        [
            "git",
            "-C",
            str(directory),
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            *SOURCE_FILES,
        ],
        text=True,
    )
    if dirty:
        raise ValueError("The pinned AnyTool prompt/schema files have local modifications")
    prompts = {
        name: assignment(directory / "anytool/prompt_template.py", name)
        for name in (
            "META_AGENT_PROMPT",
            "CATEGORY_AGENT_PROMPT",
            "TOOL_AGENT_PROMPT",
            "CHECK_SOLVABLE_BY_FUNCTION_PROMPT",
        )
    }
    prompts["CATEGORY_AGENT_PROMPT"] = prompts["CATEGORY_AGENT_PROMPT"].replace(
        "{leaf_tool_number}", str(leaf_tool_number)
    )
    # The adapted retriever receives catalog descriptions and sufficiency checks.
    prompts["TOOL_AGENT_PROMPT"] = prompts["TOOL_AGENT_PROMPT"].replace(
        "In the middle step, you may be provided with feedback on these apis.\n", ""
    )
    api_file = directory / "anytool/api_database_function.py"
    main_file = directory / "scripts/main.py"
    functions = {
        name: assignment(api_file, name + "_function")
        for name in (
            "get_tools_in_category",
            "get_tools_descriptions",
            "add_apis_into_api_pool",
            "check_if_request_solvable",
        )
    }
    for name in ("create_agent_category_level", "create_agent_tool_level", "finish"):
        functions[name] = assignment(main_file, name + "_function")
    functions["solvable_finish"] = assignment(
        directory / "anytool/verifier.py", "solvable_finish_function"
    )
    # Upstream describes an API list but incorrectly declares its type as null.
    functions["add_apis_into_api_pool"] = copy.deepcopy(functions["add_apis_into_api_pool"])
    functions["add_apis_into_api_pool"]["parameters"]["properties"]["api_list"] = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                key: {"type": "string"} for key in ("category_name", "tool_name", "api_name")
            },
            "required": ["category_name", "tool_name", "api_name"],
        },
    }
    provenance = {
        "commit": commit,
        "source_sha256": {name: file_sha256(directory / name) for name in SOURCE_FILES},
        "adaptations": [
            "Typed API-list JSON schema replaces upstream null schema",
            "Executor-feedback sentence removed from tool-agent prompt",
        ],
    }
    return prompts, functions, provenance
