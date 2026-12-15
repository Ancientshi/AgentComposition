"""Online benchmark services. Inputs and runtime assets are supplied separately."""

import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ASSETS = PACKAGE / "skillsbench_assets"
SIMULATOR = os.getenv("SIMULATOR_MODEL", "gpt-5.6-luna")
JUDGE = os.getenv("JUDGE_MODEL", "gpt-5.6-terra")
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "low")


def output_root(panel):
    return Path(os.getenv("E2E_OUTPUT_DIR", PACKAGE / "runs")).resolve() / panel
