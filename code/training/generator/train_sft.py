"""Guarded causal-LM SFT with explicit, prevalidated completion labels."""

import argparse
import hashlib
import json
import pathlib
from itertools import islice

from agentcomposition.paths import (
    BASE_MODEL as AC_BASE_MODEL,
)
from compact_context import (
    VERSION,
    components,
    encode_supervision,
    query_hash,
    query_key,
)
from prepare_629 import FROZEN
from prepare_sft import read_rows, sha_file
from split_629 import ASSIGNMENT_SHA256, EXPECTED, _overlaps

LLAMA3_VOCAB = "82996e5b5af3671dfa18922373bd898d5dce267d185176d1569abe70fec4b333"
BOS, EOS = 128000, 128001
# Masking changes the query text and its digest. Keep the source and public
# assignments paired with their own frozen test manifests.
MANIFEST_BY_SPLIT = {
    ASSIGNMENT_SHA256: FROZEN,
    "276fe1ebef2fec3ea15502a6a59f140b6796a8d41fa4597d9a7c19c5823b53f0": "eb9c4abdb3898e364e843a79f0156cac75ebc6a1832212681a68daabe8dc4ec7",
}


def validate_629(queries, identities, result, expected_assignment):
    assignments = {}
    for split, keys in queries.items():
        count, pairs = EXPECTED[split]
        # The frozen test manifest has one row per query, without reference labels.
        if len(keys) != count or result[split]["rows"] != (count if split == "test" else pairs):
            raise ValueError(f"Unexpected {split} query or row count")
        if len({identities[q][0]["qid"] for q in keys}) != count:
            raise ValueError(f"Duplicate source qid in {split}")
        assignments.update(dict.fromkeys(keys, split))
    # Reuse the split audit for source IDs, NFKC/casefolded queries and first turns.
    _overlaps(identities, assignments)
    digest = hashlib.sha256()
    for q in sorted(assignments):
        name = "validation" if assignments[q] == "valid" else assignments[q]
        digest.update(f"{q}\0{name}\n".encode())
    if digest.hexdigest() != expected_assignment:
        raise ValueError("SFT queries differ from the frozen seed-42 assignment")


def validate_tokenizer(tokenizer, report, data_dir, max_seq_len):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None or (tokenizer.bos_token_id, tokenizer.eos_token_id) != (BOS, EOS):
        raise ValueError("Expected a fast Llama 3 tokenizer with BOS 128000 and EOS 128001")
    vocab = backend.get_vocab(with_added_tokens=False)
    digest = hashlib.sha256(json.dumps(vocab, sort_keys=True, separators=(",", ":")).encode())
    if digest.hexdigest() != report["tokenizer_vocab_sha256"]:
        raise ValueError("Tokenizer vocabulary differs from prepared SFT data")
    for split in ("train", "valid"):
        for line, row in islice(read_rows(data_dir / f"sft_{split}.jsonl"), 3):
            encoded = encode_supervision(row["prompt"], row["target"], tokenizer, max_seq_len)
            if any(row[key] != value for key, value in encoded.items()):
                raise ValueError(f"Tokenizer encoding differs at {split} line {line}")


def validate_data(data_dir, max_seq_len):
    report = json.loads((data_dir / "preparation_report.json").read_text())
    manifest = data_dir / "test_manifest.frozen.jsonl"
    if sha_file(manifest) != report["test_manifest_sha256"]:
        raise ValueError("Frozen test manifest hash changed")
    portable = "split_assignment_sha256" in report or "tokenizer_vocab_sha256" in report
    if portable:
        if (
            report.get("split_assignment_sha256") not in MANIFEST_BY_SPLIT
            or report.get("tokenizer_vocab_sha256") != LLAMA3_VOCAB
            or report["test_manifest"] != manifest.name
            or report["test_manifest_sha256"] != MANIFEST_BY_SPLIT[report["split_assignment_sha256"]]
        ):
            raise ValueError("Unexpected portable SFT split, manifest or tokenizer")
        inputs = data_dir / "test_inputs.jsonl"
        if inputs.exists() and sha_file(inputs) != report["outputs_sha256"]["test_inputs"]:
            raise ValueError("Test inputs changed since preparation")
    elif sha_file(pathlib.Path(report["test_manifest"])) != report["test_manifest_sha256"]:
        raise ValueError("Original test manifest changed")
    frozen = [x for _, x in read_rows(manifest)]
    forbidden = {query_key(x["query"]) for x in frozen}
    queries = {}
    result = {}
    if portable:
        queries["test"] = forbidden
        result["test"] = {"rows": len(frozen), "queries": len(forbidden)}
        identities = {query_key(x["query"]): [dict(x, partii_qids=[])] for x in frozen}
    for split in ["train", "valid"]:
        p = data_dir / f"sft_{split}.jsonl"
        if sha_file(p) != report["outputs_sha256"][split]:
            raise ValueError(f"{split} data changed since preparation")
        seen = set()
        n = 0
        mi = 10**9
        ma = 0
        for _, row in read_rows(p):
            q = query_key(row["query"])
            seen.add(q)
            if q in forbidden:
                raise ValueError("Fixed test query found in training/dev")
            ids, labels = row["input_ids"], row["labels"]
            n += 1
            if row["completion"] != row["target"]:
                raise ValueError("Stale completion")
            if len(components(row["target"])[1]) > report.get("budgets", {}).get("max_tools", 6):
                raise ValueError("Target exceeds the configured inference tool limit")
            if not 0 < len(ids) <= max_seq_len or len(ids) != len(labels):
                raise ValueError("Bad sequence length")
            k = next((i for i, v in enumerate(labels) if v != -100), None)
            if k is None or k == 0 or labels[k:] != ids[k:]:
                raise ValueError("Invalid completion supervision")
            if len(row["attention_mask"]) != len(ids) or not all(row["attention_mask"]):
                raise ValueError("Unexpected attention mask")
            if portable:
                if row["split"] != split or row["query_hash"] != query_hash(q) or not row["qid"]:
                    raise ValueError(f"Invalid {split} query identity")
                identity = {"query": row["query"], "qid": row["qid"], "partii_qids": []}
                if identities.setdefault(q, [identity])[0] != identity:
                    raise ValueError("Inconsistent query or qid across configurations")
                if (
                    ids[0] != BOS
                    or ids[-1] != EOS
                    or k >= len(ids) - 1
                    or k != row["compression"]["prompt_tokens"]
                    or k > report["budgets"]["prompt"]
                    or len(ids) > report["budgets"]["sequence"]
                    or row["attention_mask"] != [1] * len(ids)
                ):
                    raise ValueError(f"Invalid {split} token boundaries or mask")
            mi = min(mi, len(ids) - k)
            ma = max(ma, len(ids))
        if not n:
            raise ValueError("Empty split")
        queries[split] = seen
        result[split] = {
            "rows": n,
            "queries": len(seen),
            "min_answer_tokens": mi,
            "max_sequence_tokens": ma,
        }
    if queries["train"] & queries["valid"]:
        raise ValueError("Train/dev query overlap")
    if portable:
        validate_629(queries, identities, result, report["split_assignment_sha256"])
    return report, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=pathlib.Path, required=True)
    ap.add_argument("--output_dir", type=pathlib.Path, help="Required for training")
    ap.add_argument("--model_name", default=str(AC_BASE_MODEL))
    ap.add_argument("--max_seq_len", type=int, default=8192)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save_steps", type=int, default=100)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_embeddings", type=int, choices=[0, 1], default=1)
    ap.add_argument("--resume_checkpoint", type=pathlib.Path)
    ap.add_argument("--preflight_only", action="store_true")
    args = ap.parse_args()
    if not args.preflight_only and args.output_dir is None:
        ap.error("--output_dir is required for training")
    report, verified = validate_data(args.data_dir, args.max_seq_len)
    portable = "split_assignment_sha256" in report
    if (
        not portable
        and pathlib.Path(args.model_name).resolve() != pathlib.Path(report["tokenizer"]).resolve()
    ):
        raise ValueError("Prepared token IDs belong to a different base model/tokenizer")
    if args.preflight_only:
        print(
            json.dumps(
                {
                    "status": "passed",
                    "validated": verified,
                    "test_manifest_sha256": report["test_manifest_sha256"],
                },
                indent=2,
            )
        )
        return
    import torch
    from accelerate import PartialState
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    state = PartialState()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    if portable:
        validate_tokenizer(tokenizer, report, args.data_dir, args.max_seq_len)
    out = args.output_dir
    signature = {
        "data_sha256": report["outputs_sha256"],
        "test_manifest_sha256": report["test_manifest_sha256"],
        "context_version": VERSION,
        "context_sha256": sha_file(pathlib.Path(__file__).with_name("compact_context.py")),
        "max_prompt_tokens": report["budgets"]["prompt"],
        "trainer_sha256": sha_file(__file__),
        "model_name": args.model_name,
        "training": {
            k: getattr(args, k)
            for k in [
                "max_seq_len",
                "epochs",
                "batch_size",
                "grad_accum",
                "lr",
                "save_steps",
                "warmup_steps",
                "seed",
                "train_embeddings",
            ]
        },
    }
    if state.is_main_process:
        if args.resume_checkpoint:
            if (
                not args.resume_checkpoint.is_dir()
                or out.resolve() not in args.resume_checkpoint.resolve().parents
            ):
                raise ValueError("Resume must be an explicit checkpoint in this output directory")
            if json.loads((out / "training_provenance.json").read_text()) != signature:
                raise ValueError("Resume data/code/training signature changed")
        else:
            if out.exists() and any(out.iterdir()):
                raise ValueError(
                    "Output directory is not empty. Never automatically resume an old model."
                )
            out.mkdir(parents=True, exist_ok=True)
            (out / "training_provenance.json").write_text(json.dumps(signature, indent=2))
            (out / "data_validation.json").write_text(json.dumps(verified, indent=2))
    state.wait_for_everyone()
    set_seed(args.seed)
    config = AutoConfig.from_pretrained(args.model_name, local_files_only=True)
    if args.max_seq_len > config.max_position_embeddings:
        raise ValueError("Requested sequence exceeds base-model context length")
    tokenizer.pad_token = tokenizer.eos_token
    ds = {}
    for split in ["train", "valid"]:
        d = load_dataset("json", data_files=str(args.data_dir / f"sft_{split}.jsonl"), split="train")
        ds[split] = d.select_columns(["input_ids", "attention_mask", "labels"])
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, local_files_only=True, torch_dtype=torch.bfloat16
    )
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            modules_to_save=["embed_tokens", "lm_head"] if args.train_embeddings else None,
        ),
    )
    if state.is_main_process:
        model.print_trainable_parameters()
    training = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=args.save_steps,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=None, padding=True, label_pad_token_id=-100
    )
    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=ds["train"],
        eval_dataset=ds["valid"],
        processing_class=tokenizer,
        data_collator=collator,
    )
    train = trainer.train(
        resume_from_checkpoint=str(args.resume_checkpoint) if args.resume_checkpoint else None
    )
    trainer.save_model(str(out))
    trainer.save_state()
    metrics = trainer.evaluate()
    if state.is_main_process:
        tokenizer.save_pretrained(str(out))
        (out / "metrics.json").write_text(
            json.dumps({"train": train.metrics, "dev": metrics}, indent=2)
        )
        print(f"Saved model to {out}; evaluate recommendation metrics separately on fixed test.")


if __name__ == "__main__":
    main()
