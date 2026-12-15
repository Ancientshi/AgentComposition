"""Build the record-backed CSVs. Manuscript transcriptions stay untouched."""

import argparse
import difflib
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_traces
import online
import ranking
import recovery
import supplement
import validity

ROOT = Path(__file__).resolve().parents[1]


def split_summary(records):
    """Count queries by original split and verify the archived exposure flags."""
    # Public ID prefix, numeric width, query count and configuration count.
    expected = {
        "train": ("tr", 4, 5022, 12180),
        "valid": ("v", 4, 627, 1507),
        "test": ("q", 3, 629, 1514),
    }
    sources = {split: {} for split in expected}
    configurations = Counter()
    old_configurations = Counter()
    seen = set()
    for row in ranking.read(records / "agentselect_split.csv"):
        query, split, old = row["query_id"], row["split"], row["source_split"]
        if query in seen or split not in expected or old not in expected:
            raise ValueError(f"Duplicate query or invalid split for {query}")
        if row["configurations"] not in {"1", "2", "3", "4", "5"}:
            raise ValueError(f"Expected 1 to 5 configurations for {query}")
        seen.add(query)
        sources[split][query] = old
        configurations[split] += int(row["configurations"])
        old_configurations[old] += int(row["configurations"])

    summary = []
    for split, (prefix, width, count, pairs) in expected.items():
        ids = {f"{prefix}{i:0{width}d}" for i in range(1, count + 1)}
        if sources[split].keys() != ids or configurations[split] != pairs:
            raise ValueError(f"Unexpected AgentSelect query IDs or configuration count in {split}")
        counts = Counter(sources[split].values())
        summary.append(
            {
                "split": split,
                "queries": len(sources[split]),
                "configurations": configurations[split],
                **{f"from_old_{old}": counts[old] for old in expected},
            }
        )

    # Six invalid configurations were removed from the original 100-query test set.
    old_queries = Counter(old for group in sources.values() for old in group.values())
    if old_queries != {"train": 5568, "valid": 616, "test": 94} or old_configurations != {
        "train": 13583,
        "valid": 1524,
        "test": 94,
    }:
        raise ValueError("Unexpected original AgentSelect split counts")

    ranked = set()
    for row in ranking.read(records / "table02_critic_ranks.csv"):
        query = row["query_id"]
        flag = "1" if sources["test"].get(query) == "train" else "0"
        if query not in sources["test"] or row["generator_train_match"] != flag:
            raise ValueError(f"Generator training exposure disagrees with source split for {query}")
        ranked.add(query)
    if ranked != sources["test"].keys():
        raise ValueError("Missing test queries in the archived critic rankings")
    return summary


def render(target):
    for module in (recovery, ranking, online, supplement, validity):
        module.build(ROOT / "records", target)
    ranking.write(target / "agentselect_split.csv", split_summary(ROOT / "records"))
    ranking.write(target / "trace_coverage.csv", check_traces.verify(ROOT / "records"))
    check_traces.write_index(ROOT / "records", target / "online_runs.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Rebuild in a temporary directory and compare without writing",
    )
    args = parser.parse_args()
    published = ROOT / "results"
    published.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        render(out)
        computed = {p.name for p in out.glob("*.csv")}
        if not computed:
            raise SystemExit("No tables generated")
        if args.check:
            changed = []
            for name in sorted(computed | {p.name for p in published.glob("*.csv")}):
                result, reference = out / name, published / name
                if not result.exists() or not reference.exists():
                    changed.append(name)
                elif result.read_bytes() != reference.read_bytes():
                    changed.append(name)
                    diff = difflib.unified_diff(
                        reference.read_text().splitlines(),
                        result.read_text().splitlines(),
                        fromfile=name,
                        tofile="rebuilt/" + name,
                        lineterm="",
                    )
                    print("\n".join(list(diff)[:10]))
            if changed:
                raise SystemExit("Different or missing tables: " + ", ".join(changed))
            print(f"Verified {len(computed)} CSVs against the supplied records.")
        else:
            for name in sorted(computed):
                (published / name).write_bytes((out / name).read_bytes())
            print(f"Rebuilt {len(computed)} CSVs in {published}")
        print("Excluded results/reported/ (paper values only).")


if __name__ == "__main__":
    main()
