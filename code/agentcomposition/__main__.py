"""Preview or run a training or service recipe from the source tree."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from string import Template

from .paths import ROOT, BASE_MODEL, EASYREC_MODEL


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    recipes = {path.stem: path for path in sorted((ROOT / "configs").glob("*.json"))}
    parser.add_argument("recipe", nargs="?", choices=recipes)
    parser.add_argument("--list", action="store_true", help="List available recipes")
    parser.add_argument("--execute", action="store_true", help="Execute the displayed command")
    argv = sys.argv[1:]
    marker = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:marker])
    if args.list or not args.recipe:
        for name, path in recipes.items():
            config = json.loads(path.read_text(encoding="utf-8"))
            tag = " (uses a paid API)" if config.get("paid_api") else ""
            print(f"{name:26} {config['category']}{tag}")
        return

    recipe = json.loads(recipes[args.recipe].read_text(encoding="utf-8"))
    paths = [
        ROOT,
        ROOT / "inference",
        ROOT / "baselines",
        ROOT / "models",
        ROOT / "models/easyrec",
        ROOT / "training/generator",
        ROOT / "services/critic",
        ROOT / "retrieval",
    ]
    env = dict(
        os.environ,
        PYTHON=sys.executable,
        ROOT=str(ROOT),
        AGENTCOMPOSITION_ROOT=str(ROOT),
        BASE_MODEL=str(BASE_MODEL.resolve()),
        EASYREC_MODEL=str(EASYREC_MODEL.resolve()),
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [str(p) for p in paths] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    print("Inputs:", ", ".join(recipe["requires"]))
    if recipe.get("note"):
        print(recipe["note"])
    if recipe.get("paid_api"):
        print(
            "Teacher labeling sends the supplied examples to the configured API and can incur charges."
        )
    for template in recipe["commands"]:
        command = [Template(arg).substitute(env) for arg in template] + argv[marker + 1 :]
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
