"""Reproduce and verify the seed-42 split of the prepared V10 pairs."""

import random
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations

from compact_context import components, query_hash, query_key

SEED = 42
ASSIGNMENT_SHA256 = "df3062fc0474316984a4b1fd9965a5e49ea45176ee35bc38a5b0e71676b3df33"
EXPECTED = {"train": (5022, 12180), "valid": (627, 1507), "test": (629, 1514)}
PLACEHOLDERS = {
    "<llm_default>",
    "<llm_default_llm>",
    "<llm_unk>",
    "<llm_unknown>",
    "<llm_human>",
    "<llm_backbone_llm>",
    "<llm_backbone>",
}


def _prepare(rows):
    by_query = defaultdict(list)
    sizes = defaultdict(list)
    seen = set()
    excluded = Counter()
    for row in rows:
        q = query_key(row["query"])
        models, tools = components(row["target"])
        # Configurations are sets even when tool serialization differs.
        key = (q, tuple(sorted(models)), tuple(sorted(tools)))
        if key in seen:
            excluded["duplicate"] += 1
            continue
        seen.add(key)
        if not q or len(models) != 1 or not tools:
            excluded["empty_or_malformed"] += 1
        elif models[0].lower() in PLACEHOLDERS:
            excluded["placeholder_llm"] += 1
        elif len(tools) > 6:
            excluded["more_than_six_tools"] += 1
        else:
            by_query[q].append(row)
            sizes[q].append(len(tools))
    return by_query, sizes, excluded


def _families(by_query):
    """Link queries transitively, keeping source and PartII IDs in separate namespaces."""
    parent = {q: q for q in by_query}

    def find(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    owners = {}
    for q, pairs in by_query.items():
        for row in pairs:
            ids = [("source", row["qid"])]
            ids.extend(("partii", key) for key in row["partii_qids"])
            for key in ids:
                if not key[1]:
                    raise ValueError("Missing query identifier")
                a, b = find(q), find(owners.setdefault(key, q))
                parent[max(a, b)] = min(a, b)
    families = defaultdict(list)
    for q in by_query:
        families[find(q)].append(q)
    return list(families.values())


def _allocate(families, sizes):
    n = len(sizes)
    targets = {"train": int(n * 0.8), "valid": int(n * 0.1)}
    targets["test"] = n - sum(targets.values())
    strata = defaultdict(list)
    for family in families:
        lengths = [k for q in family for k in sizes[q]]
        strata[min(lengths), max(lengths)].append(sorted(family))

    # The two shuffles and stable sort are part of the archived split protocol.
    rng = random.Random(SEED)
    queue = []
    totals = {}
    for s in sorted(strata):
        bucket = sorted(strata[s])
        totals[s] = sum(map(len, bucket))
        rng.shuffle(bucket)
        queue.extend((s, family) for family in bucket)
    rng.shuffle(queue)
    queue.sort(key=lambda item: -len(item[1]))

    counts, used = Counter(), Counter()
    assignments = {}
    for s, family in queue:
        size = len(family)
        eligible = [k for k in targets if counts[k] + size <= targets[k]]

        def deficit(k, s=s):
            quota = totals[s] * targets[k] / n
            return (
                (quota - used[s, k]) / max(1, quota),
                (targets[k] - counts[k]) / max(1, targets[k]),
            )

        # max resolves equal scores in train, valid, test order.
        split = max(eligible or targets, key=deficit)
        counts[split] += size
        used[s, split] += size
        for q in family:
            assignments[q] = split
    return assignments


def _normalized(text):
    return query_key(unicodedata.normalize("NFKC", text).casefold())


def _overlaps(by_query, assignments):
    indexes = {k: defaultdict(set) for k in EXPECTED}
    for q, pairs in by_query.items():
        index = indexes[assignments[q]]
        index["query"].add(q)
        index["normalized_query"].add(_normalized(q))
        for row in pairs:
            index["source_qid"].add(row["qid"])
            index["partii_qid"].update(row["partii_qids"])
            # V10 serializes the user request and the AI response on separate lines.
            first = re.split(r"(?im)^\s*AI:", row["query"], maxsplit=1)[0]
            index["first_turn"].add(re.sub(r"^user:\s*", "", _normalized(first)))
    checks = {}
    for a, b in combinations(indexes, 2):
        check = {
            f"{key}_overlap": len(values & indexes[b][key]) for key, values in indexes[a].items()
        }
        if any(check.values()):
            raise ValueError(f"Overlapping {a} and {b} identities: {check}")
        checks[f"{a}__{b}"] = check
    return checks


def assign(rows, frozen):
    """Return ordered query-hash groups and an aggregate audit.

    Pass V10 rows in original train, valid, test order and the ordered 629-query
    manifest. Only retained rows acquire a split field, after every check passes.
    """
    by_query, sizes, excluded = _prepare(rows)
    if len(rows) != 15207 or excluded != {"placeholder_llm": 5, "empty_or_malformed": 1}:
        raise ValueError("Expected the original 15,207 V10 pairs and six invalid configurations")
    families = _families(by_query)
    assignments = _allocate(families, sizes)
    digest = sha256()
    for q in sorted(assignments):
        # The historical digest spells the validation split in full.
        name = "validation" if assignments[q] == "valid" else assignments[q]
        digest.update(f"{q}\0{name}\n".encode())
    if digest.hexdigest() != ASSIGNMENT_SHA256:
        raise ValueError("Assignment digest differs from the archived seed-42 split")

    # Verify the frozen manifest independently, without using it for allocation.
    test_ids = dict.fromkeys(
        (q, r["qid"]) for q, pairs in by_query.items() if assignments[q] == "test" for r in pairs
    )
    if len(frozen) != 629 or list(test_ids) != [(query_key(r["query"]), r["qid"]) for r in frozen]:
        raise ValueError("Frozen test queries, IDs or order differ from the reconstructed split")

    stats = {}
    for split, expected in EXPECTED.items():
        queries = [q for q in by_query if assignments[q] == split]
        pairs = [r for q in queries for r in by_query[q]]
        if (len(queries), len(pairs)) != expected:
            raise ValueError(f"Unexpected query or pair count in {split}")
        lengths = Counter(k for q in queries for k in sizes[q])
        stats[split] = {
            "queries": len(queries),
            "pairs": len(pairs),
            "pair_tool_count_distribution": dict(sorted(lengths.items())),
            "old_split_pair_counts": dict(Counter(r["origin"] for r in pairs)),
            "queries_previously_in_generator_train": len(
                {query_key(r["query"]) for r in pairs if r["origin"] == "train"}
            ),
        }
    audit = {
        "seed": SEED,
        "assignment_sha256": digest.hexdigest(),
        "total_queries": len(by_query),
        "total_pairs": sum(map(len, by_query.values())),
        "source_query_families": len(families),
        "multi_query_families": sum(len(f) > 1 for f in families),
        "excluded": dict(excluded),
        "splits": stats,
        "overlap_checks": _overlaps(by_query, assignments),
    }
    groups = {}
    for q, pairs in by_query.items():
        groups[query_hash(q)] = pairs
        for row in pairs:
            row["split"] = assignments[q]
    return groups, audit
