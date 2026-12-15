"""Build compact SFT rows and inference inputs for the reconstructed 629 split.

This offline baseline retrieves training neighbors and catalog tools by lexical
similarity. It does not reuse the archived retrievers or their cached prompts.
"""

import argparse
import hashlib
import heapq
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from compact_context import (
    VERSION,
    build_prompt,
    components,
    encode_supervision,
    query_hash,
    shorten,
)
from prepare_629 import FROZEN, json_line, read, sha_file
from split_629 import ASSIGNMENT_SHA256, EXPECTED
from tokenizers import Tokenizer


class LlamaTokenizer:
    eos_token = "<|end_of_text|>"

    def __init__(self, path):
        self.raw = Tokenizer.from_file(str(path))
        self.raw.no_truncation()
        self.raw.no_padding()
        vocab = self.raw.get_vocab(with_added_tokens=False)
        self.digest = hashlib.sha256(
            json.dumps(vocab, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if (
            self.digest != "82996e5b5af3671dfa18922373bd898d5dce267d185176d1569abe70fec4b333"
            or self.encode("hello") != [128000, 15339]
            or self.encode(self.eos_token, False) != [128001]
        ):
            raise ValueError("Expected a Llama 3 tokenizer with BOS enabled and EOS 128001")

    def encode(self, text, add_special_tokens=True):
        return self.raw.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens):
        return self.raw.decode(ids, skip_special_tokens=skip_special_tokens)


def terms(text):
    return sorted(set(re.findall(r"[^\W_]{2,}", text.casefold())))


class Index:
    """Cosine retrieval with binary term frequency and smoothed inverse document frequency."""

    def __init__(self, documents):
        postings = defaultdict(list)
        for i, text in enumerate(documents):
            for word in terms(text):
                postings[word].append(i)
        n = len(documents)
        self.postings = {}
        norms = [0.0] * n
        for word, ids in postings.items():
            if len(ids) > 0.1 * n:
                continue
            weight = math.log((n + 1) / (len(ids) + 1)) ** 2
            self.postings[word] = (weight, ids)
            for i in ids:
                norms[i] += weight
        self.norms = [math.sqrt(x) for x in norms]

    def nearest(self, text, k, exclude=None):
        scores = defaultdict(float)
        for word in terms(text):
            if word in self.postings:
                weight, ids = self.postings[word]
                for i in ids:
                    scores[i] += weight
        scores.pop(exclude, None)
        return heapq.nsmallest(k, scores, key=lambda i: (-scores[i] / self.norms[i], i))


def catalog(path, tokenizer):
    profiles = {}
    tools = []
    with zipfile.ZipFile(path) as z:
        for r in map(json.loads, z.open("Dataset/llms.jsonl")):
            name = re.sub(r"\s", "_", r["name"].strip())
            strengths = ", ".join(r.get("strengths", []))
            profiles[f"<LLM_{name}>"] = shorten(strengths or r["description"], tokenizer, 48)
        for r in map(json.loads, z.open("Dataset/tools.jsonl")):
            token = r["name"]
            if components(token)[1] == [token]:
                tools.append(token)
                profiles[token] = shorten(r["description"], tokenizer, 32)
    return profiles, tools


def include_training_resources(ranked, required, rng):
    """Mix missing supervised positives into the training inventory only."""
    for name in dict.fromkeys(required):
        if name not in ranked:
            ranked.insert(rng.randrange(len(ranked) + 1), name)


class Retrieval:
    def __init__(self, train, profiles, tools):
        self.train = train
        self.profiles = profiles
        self.tools = tools
        self.history = Index([r["query"] for r in train])
        self.inventory = Index([t + " " + profiles[t] for t in tools])
        counts = Counter(c["llm"] for r in train for c in r["references"])
        self.priors = list(dict(counts.most_common()))

    def context(self, query, training_index=None):
        neighbors = self.history.nearest(query, 64, exclude=training_index)
        models, bundles = {}, {}
        for i in neighbors:
            for c in self.train[i]["references"]:
                models[c["llm"]] = None
                bundles[tuple(c["tools"])] = None
        models = list(dict.fromkeys([*models, *self.priors]))[:20]
        bundles = list(bundles)[:12]
        singles = [self.tools[i] for i in self.inventory.nearest(query, 12)]
        if training_index is not None:
            positives = self.train[training_index]["references"]
            rng = random.Random("train-42:" + query_hash(query))
            include_training_resources(models, (r["llm"] for r in positives), rng)
            seen = {t for b in bundles for t in b}
            include_training_resources(
                singles, (t for r in positives for t in r["tools"] if t not in seen), rng
            )
        tools = list(dict.fromkeys([t for b in bundles for t in b] + singles))
        lines = ["cf_retrieved_llm:", "  " + " ".join(models), "cf_retrieved_tool_bundle:"]
        lines.extend("  {" + " ".join(b) + "} [" + str(i) + "]" for i, b in enumerate(bundles, 1))
        lines.extend(["semantic_retrieved_tool:", "  " + " ".join(singles), "evidence:"])
        for token in models + tools:
            if desc := self.profiles.get(token):
                lines.append(f"  token={token} | desc={desc}")
        return "\n".join(lines)


def encode(data, out, tokenizer, retrieval, train):
    stats = {}
    for split in ("train", "valid", "test"):
        label_free = split == "test"
        rows = (
            train
            if split == "train"
            else read(data / ("test_manifest.frozen.jsonl" if label_free else "valid.jsonl"))
        )
        name = "test_inputs.jsonl" if label_free else f"sft_{split}.jsonl"
        counts = Counter()
        with (out / name).open("x", encoding="utf-8") as dest:
            for i, row in enumerate(rows):
                q = row["query"]
                context = retrieval.context(q, i if split == "train" else None)
                prompt, info = build_prompt(context, q, tokenizer)
                counts["queries"] += 1
                counts["max_prompt_tokens"] = max(counts["max_prompt_tokens"], info["prompt_tokens"])
                if label_free:
                    dest.write(
                        json_line({"query_id": row["sample_id"], "query": q, "context": context})
                    )
                    continue
                available = set().union(*components(context))
                for c in row["references"]:
                    target = " ".join([c["llm"], "<TOOL_SEP>", *c["tools"], "<SPECIAL_END>"])
                    reachable = {c["llm"], *c["tools"]} <= available
                    if split == "train" and not reachable:
                        raise ValueError("Training target outside its context")
                    encoded = encode_supervision(prompt, target, tokenizer)
                    sft = dict(
                        query_id=row["query_id"],
                        qid=row["qid"],
                        query=q,
                        query_hash=query_hash(q),
                        split=split,
                        prompt=prompt,
                        target=target,
                        completion=target,
                        compression=info,
                        target_in_candidates=reachable,
                        **encoded,
                    )
                    dest.write(json_line(sft))
                    counts["pairs"] += 1
                    counts["reachable_pairs"] += int(reachable)
                    counts["max_sequence_tokens"] = max(
                        counts["max_sequence_tokens"], len(encoded["input_ids"])
                    )
        if counts["queries"] != EXPECTED[split][0] or (
            not label_free and counts["pairs"] != EXPECTED[split][1]
        ):
            raise ValueError(f"Incomplete {split} output")
        stats[split] = dict(counts)
        print(split, stats[split], flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--catalog", type=Path, required=True, help="AgentSelect ZIP with Dataset/{llms,tools}.jsonl"
    )
    parser.add_argument("--tokenizer", type=Path, required=True, help="Llama 3 tokenizer.json")
    args = parser.parse_args()
    data = args.data_dir
    files = ["sft_train.jsonl", "sft_valid.jsonl", "test_inputs.jsonl", "preparation_report.json"]
    if any((data / f).exists() for f in files):
        raise SystemExit("Use a fresh split directory to avoid overwriting SFT outputs.")
    split = json.loads((data / "split_report.json").read_text())
    if (
        split["assignment_sha256"] != ASSIGNMENT_SHA256
        or sha_file(data / "test_manifest.frozen.jsonl") != FROZEN
    ):
        raise ValueError("Unexpected AgentSelect partition")
    for name in ("train.jsonl", "valid.jsonl"):
        if sha_file(data / name) != split["files"][name]:
            raise ValueError(f"{name} changed after split preparation")
    tokenizer = LlamaTokenizer(args.tokenizer)
    train = list(read(data / "train.jsonl"))
    profiles, tools = catalog(args.catalog, tokenizer)
    retrieval = Retrieval(train, profiles, tools)
    with TemporaryDirectory(dir=data) as tmp:
        out = Path(tmp)
        stats = encode(data, out, tokenizer, retrieval, train)
        report = {
            "version": VERSION,
            "split_assignment_sha256": ASSIGNMENT_SHA256,
            "test_manifest": "test_manifest.frozen.jsonl",
            "test_manifest_sha256": FROZEN,
            "test_samples": 629,
            "tokenizer": "Meta-Llama-3-8B",
            "tokenizer_vocab_sha256": tokenizer.digest,
            "tokenizer_file_sha256": sha_file(args.tokenizer),
            "catalog_sha256": sha_file(args.catalog),
            "retrieval": "Offline lexical baseline. Training neighbors exclude self. Only training inventories include supervised positives.",
            "budgets": {"prompt": 6144, "sequence": 8192, "max_tools": 6},
            "outputs_sha256": {
                "train": sha_file(out / files[0]),
                "valid": sha_file(out / files[1]),
                "test_inputs": sha_file(out / files[2]),
            },
            "stats": stats,
        }
        (out / files[-1]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for name in files:
            (out / name).rename(data / name)


if __name__ == "__main__":
    main()
