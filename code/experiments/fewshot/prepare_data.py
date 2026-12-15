"""Build a matched four-query adaptation / fifteen-query validation dataset."""

import os, argparse, hashlib, json, shutil, sys
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--job-root", type=Path, required=True)
    ap.add_argument("--adapter", type=Path)
    a = ap.parse_args()
    N, J = a.source, a.job_root
    plan = read(J / "RUN_PLAN.json")
    S = N / "skillsbench_reverse_split_20261109"
    D = J / "data"
    D.mkdir(exist_ok=False)
    pool = read(S / "train_manifest.json")
    test = read(S / "test_manifest.json")
    pids = {r["sample_id"] for r in pool}
    assert set(plan["train_ids"]) | set(plan["val_ids"]) == pids and not set(plan["train_ids"]) & set(
        plan["val_ids"]
    )
    assert plan["test_ids"] == [r["sample_id"] for r in test] and not pids & set(plan["test_ids"])
    questions = read(N / "dataset/SkillBench/canonical/questions/merge.json")
    agents = read(N / "dataset/SkillBench/agents/merge.json")
    ranks = read(N / "dataset/SkillBench/canonical/rankings/merge.json")["rankings"]
    frozen = {r["sample_id"]: r for r in read(N / "EXP/SkillBench_FROZEN_97/prepared.json")}
    inventory = read(N / "skillbench_eval_work/inputs.json")
    catalog = read(S / "catalog_map.json")
    lm = {v: k for k, v in catalog["llms"].items()}
    tool = {v: k for k, v in catalog["components"].items()}
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training/generator"))
    from compact_context import encode_supervision
    from transformers import AutoTokenizer

    source = a.adapter or N / "model_save/generative_v10_compact"
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    tok.pad_token = tok.eos_token
    base_tok = AutoTokenizer.from_pretrained(
        os.environ.get("BASE_MODEL", "checkpoints/base/Meta-Llama-3-8B"), local_files_only=True
    )
    base_tok.pad_token = base_tok.eos_token

    def records(ids, max_targets):
        records = []
        for sid in ids:
            seen = set()
            q = frozen[sid]
            for aid in ranks[sid]:
                ag = agents[aid]
                name = (ag.get("M") or {}).get("name")
                if not name:
                    continue
                target = (
                    lm[name]
                    + " <TOOL_SEP> "
                    + " ".join(sorted(tool[x] for x in ag["T"]["tools"]))
                    + " <SPECIAL_END>"
                )
                if target in seen:
                    continue
                seen.add(target)
                enc = encode_supervision(q["prompt"], target, tok, 8192)
                base_enc = encode_supervision(q["prompt"], target, base_tok, 8192)
                assert all(enc[k] == base_enc[k] for k in ("input_ids", "attention_mask", "labels"))
                records.append(
                    {
                        "sample_id": sid,
                        "task_id": questions[sid]["metadata"]["task_id"],
                        "agent_id": aid,
                        "query": q["query"],
                        "prompt": q["prompt"],
                        "target": target,
                        **enc,
                    }
                )
                if max_targets and len(seen) >= max_targets:
                    break
        return records

    train = records(plan["train_ids"], 2)
    val = records(plan["val_ids"], None)
    assert len({r["sample_id"] for r in train}) == 4 and len({r["sample_id"] for r in val}) == 15
    assert not {r["task_id"] for r in train} & {r["task_id"] for r in val}
    for name, rows in [("train", train), ("val", val)]:
        (D / (name + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    protocol = {
        **plan,
        "source_checkpoint": str(source),
        "base_model": os.environ.get("BASE_MODEL", "checkpoints/base/Meta-Llama-3-8B"),
        "source_checkpoint_sha256": sha(source / "adapter_model.safetensors"),
        "train_supervised_pairs": len(train),
        "val_supervised_pairs": len(val),
        "data_sha256": {name: sha(D / name) for name in ("train.jsonl", "val.jsonl")},
        "tokenizer_same_for_both": True,
        "test_manifest_sha256": sha(S / "test_manifest.json"),
        "stopping": "original quickadapt minimum task-macro validation loss, step0 included; original validation-only early stopping",
        "extra_validation_requested": False,
    }
    write(D / "protocol.json", protocol)
    for name in ("train_manifest.json", "test_manifest.json", "gold.json", "catalog_map.json"):
        p = J / "evidence" / name
        p.parent.mkdir(exist_ok=True)
        shutil.copy2(S / name, p)
    write(J / "evidence/inventory.json", {"context": inventory["context"]})
    write(
        J / "test_prompts.json",
        [{k: frozen[sid][k] for k in ("sample_id", "query", "prompt")} for sid in plan["test_ids"]],
    )
    print(
        json.dumps(
            {
                "train_queries": 4,
                "train_tasks": 3,
                "train_pairs": len(train),
                "val_queries": 15,
                "val_tasks": 13,
                "val_pairs": len(val),
                "test_queries": 78,
                "test_tasks": 63,
                "adapt_tasks": plan["adapt_tasks"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
