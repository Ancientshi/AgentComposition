import ast
import shlex
import re

GUARD = (
    "\nAvoid repeated inspections. Act early: after necessary inspection write /app/solution.py, "
    "run it to create both requested output files, then verify and correct them. "
    "Repeated identical inspections may be blocked."
)


def is_readonly_inspection(command):
    """Conservative recognition; never cache writes, test runs, or unknown code."""
    lines = command.strip().splitlines()
    if not lines:
        return False
    heredoc = re.fullmatch(r"python3?\s+-\s+<<\s*['\"]?(\w+)['\"]?", lines[0].strip())
    if heredoc and lines[-1].strip() == heredoc[1]:
        try:
            tree = ast.parse("\n".join(lines[1:-1]))
        except SyntaxError:
            return False
        modules = {"re", "json", "collections", "pathlib", "math", "itertools", "operator"}
        names = {
            "open",
            "print",
            "len",
            "range",
            "enumerate",
            "sorted",
            "list",
            "dict",
            "set",
            "tuple",
            "str",
            "int",
            "float",
            "bool",
            "any",
            "all",
            "sum",
            "min",
            "max",
            "zip",
            "isinstance",
            "Path",
            "Counter",
            "defaultdict",
            "next",
            "iter",
            "repr",
        }
        methods = {
            "read",
            "read_text",
            "read_bytes",
            "split",
            "splitlines",
            "strip",
            "lstrip",
            "rstrip",
            "startswith",
            "endswith",
            "search",
            "match",
            "fullmatch",
            "findall",
            "finditer",
            "sub",
            "group",
            "groups",
            "get",
            "setdefault",
            "update",
            "append",
            "add",
            "count",
            "join",
            "items",
            "keys",
            "values",
            "lower",
            "upper",
            "replace",
            "dumps",
            "loads",
            "sort",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(
                a.name not in modules or a.asname for a in node.names
            ):
                return False
            if isinstance(node, ast.ImportFrom) and (
                node.module not in modules or any(a.asname for a in node.names)
            ):
                return False
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Lambda, ast.AsyncFunctionDef)):
                return False
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id not in names:
                        return False
                    if node.func.id == "open":
                        mode = node.args[1] if len(node.args) > 1 else ast.Constant("r")
                        mode = next((k.value for k in node.keywords if k.arg == "mode"), mode)
                        if not isinstance(mode, ast.Constant) or mode.value not in ("r", "rt", "rb"):
                            return False
                elif not isinstance(node.func, ast.Attribute) or node.func.attr not in methods:
                    return False
        return True
    if len(lines) != 1 or any(c in command for c in ";&|><`$"):
        return False
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    if not words:
        return False
    return words[0] in {"cat", "head", "tail", "wc", "ls", "pwd", "file", "stat", "grep", "rg"} or (
        words[0] == "sed"
        and len(words) > 1
        and words[1] == "-n"
        and not any(w.startswith("-i") for w in words)
    )
