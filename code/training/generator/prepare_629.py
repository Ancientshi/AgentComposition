"""Recover the audited AgentSelect split. Only the four verified source fields are used."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from compact_context import components, query_hash
from split_629 import assign

# Each digest covers an ordered stream of [qid, query, target, PartII IDs].
# This also permits projections which omit prompts, cached retrieval and token IDs.
FIELDS = {
    "train": "9f72c0ef8330889bf586a56ee352af3a2c2e36793a68b26561b76bf25ec0af1d",
    "valid": "762c4cd03f5c4380803689d89d245dfa712fcecc53ccf17f435cb76507bfef3c",
    "test": "5b74660962846828948637afd37030cbb4b665f2f30154f9d89b50be00b4d869",
}
V10_RAW = {
    "train": "2e3b68e02c18f0fe8c248bae8c7fb80f5f05cab680e7f3ba19bf67001721ab65",
    "valid": "e513da213a45996a7a46c089b620fd08ec362a57fb9049284930c66ecfaa50cc",
    "test": "4dc31d07fea9854d7e826f943f187d960e4f6a02dda2f4f194d5e7c2dd49bd5a",
}
FROZEN = "c312e1863f5096a7614cbf128940be9555ae6e41e6e806bd543fab1fc1c3d01b"
SINGLE = "57ad443c86a3b6c950b0ba54bb6be515f9c115fff4e25a02e334a57713f6bf46"


def sha_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_line(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def read(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def source(path, origin):
    digest = hashlib.sha256()
    for line, row in enumerate(read(path), 1):
        if "source_qid_fields" in row:
            (qid,) = row["source_ids"]
            ids = [
                v["raw"]
                for v in row["source_qid_fields"]
                if v["field"] == "provenance.partii_question_ids"
            ]
        else:
            qid = row["qid"]
            ids = row.get("provenance", {}).get("partii_question_ids", [])
        q, target = row["query"], row["target"]
        digest.update(json_line([qid, q, target, ids]).encode())
        yield {
            "query": q,
            "qid": qid,
            "target": target,
            "partii_qids": ids,
            "origin": origin,
            "line": line,
        }
    if digest.hexdigest() != FIELDS[origin]:
        raise ValueError(f"V10 {origin} fields or source order changed")


def configuration(row):
    models, tools = components(row["target"])
    return {"llm": models[0], "tools": tools}


def export(out, groups, frozen, single):
    totals = Counter()
    manifest = {query_hash(x["query"]): x for x in frozen}
    if len({x["sample_id"] for x in frozen}) != 629:
        raise ValueError("Duplicate test sample ID")
    for x, y in zip(frozen, single, strict=True):
        if any(x[k] != y[k] for k in ("qid", "sample_id", "query")):
            raise ValueError("Scorer rows differ from frozen manifest")
    labels = {x["sample_id"]: configuration(x) for x in single}

    with (
        (out / "agentselect_split.csv").open("x", encoding="utf-8", newline="") as summary,
        (out / "train.jsonl").open("x", encoding="utf-8") as train,
        (out / "valid.jsonl").open("x", encoding="utf-8") as valid,
        (out / "test_references.jsonl").open("x", encoding="utf-8") as test,
        (out / "test_references_single.jsonl").open("x", encoding="utf-8") as historical,
    ):
        table = csv.writer(summary, lineterminator="\n")
        table.writerow(["query_id", "split", "source_split", "configurations"])
        for key, group in groups.items():
            row = group[0]
            split = row["split"]
            if len({(r["qid"], r["origin"]) for r in group}) != 1:
                raise ValueError("Ambiguous source identity")
            totals[split] += 1
            n = totals[split]
            anon = {"train": f"tr{n:04}", "valid": f"v{n:04}", "test": f"q{n:03}"}[split]
            table.writerow([anon, split, row["origin"], len(group)])
            configs = [configuration(r) for r in group]
            if split == "test":
                sid = manifest[key]["sample_id"]
                if labels[sid] not in configs:
                    raise ValueError(f"Historical target missing for {sid}")
                test.write(json_line({"query_id": sid, "references": configs}))
                historical.write(json_line({"query_id": sid, "references": [labels[sid]]}))
            else:
                item = {
                    "query_id": anon,
                    "qid": row["qid"],
                    "query": row["query"],
                    "references": configs,
                    "partii_qids": sorted({v for r in group for v in r["partii_qids"]}),
                    "source_split": row["origin"],
                    "source_lines": [r["line"] for r in group],
                }
                (train if split == "train" else valid).write(json_line(item))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ["train", "valid", "old-test", "manifest", "single", "output"]:
        cli.add_argument("--" + name, required=True, type=Path)
    args = cli.parse_args()
    if sha_file(args.manifest) != FROZEN or sha_file(args.single) != SINGLE:
        raise ValueError(
            "Use the archived 629 sample_manifest.jsonl and single-target test_manifest.jsonl"
        )
    files = {"train": args.train, "valid": args.valid, "test": args.old_test}
    rows = [row for split, path in files.items() for row in source(path, split)]
    frozen = list(read(args.manifest))
    groups, audit = assign(rows, frozen)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.manifest, out / "test_manifest.frozen.jsonl")
    export(out, groups, frozen, list(read(args.single)))
    audit.update(
        v10_original_sha256=V10_RAW,
        v10_fields_sha256=FIELDS,
        input_file_sha256={k: sha_file(v) for k, v in files.items()},
        single_target_input_sha256=SINGLE,
        files={f.name: sha_file(f) for f in sorted(out.iterdir())},
    )
    (out / "split_report.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("Verified seed-42 assignment", audit["assignment_sha256"])


if __name__ == "__main__":
    main()
