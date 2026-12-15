import math
import re

LABELS = [
    "ToolR@1",
    "Tool-Hit@10",
    "CompR@1",
    "CR-Hit@1",
    "CR-Hit@10",
    "CR-MRR@10",
    "RDCR@10",
    "SUCR@10",
    "OGR@10",
    "Oracle-RDCR@10",
]

FIELDS = [
    "top1_tool_recall",
    "tool_hit@10",
    "top1_component_recall",
    "top1_complete_recall",
    "cr_hit@10",
    "cr_mrr@10",
    "rdcr@10",
]


def key(llm, tools):
    return llm, tuple(sorted(set(tools) - {"<TOOL_EMPTY>", "<TOOL_SEP>"}))


def parse(text):
    text = text.split("<SPECIAL_END>")[0].split("Explanation:")[0]
    llms = re.findall(r"<LLM_[^<>\n\r]+>", text)
    tools = (set(re.findall(r"<<[^<>\n\r]+>>", text)) | set(re.findall(r"<TOOL_[^<>\n\r]+>", text))) - {
        "<TOOL_EMPTY>",
        "<TOOL_SEP>",
    }
    return (llms[0] if llms else ""), tools


def metrics(record):
    gl, gt = parse(record["dataset_example"]["target"])
    assert gl
    gc = gt | {gl}
    union = set()
    tr = []
    cr = []
    th = []
    ch = []
    seen = set()
    for p in record["results"][:10]:
        l = p.get("llm_token", "")
        t = set(p.get("tool_tokens", [])) - {"<TOOL_EMPTY>", "<TOOL_SEP>"}
        if not l and not t:
            l, t = parse(p.get("gen_text", ""))
        k = key(l, t)
        assert k not in seen
        seen.add(k)
        comps = t | ({l} if l else set())
        union |= comps
        tr.append(len(gt & t) / len(gt) if gt else 1.0)
        cr.append(len(gc & comps) / len(gc))
        th.append(gt <= t)
        ch.append(gl == l and gt <= t)
    discounts = [1 / math.log2(r + 1) for r in range(1, 11)]
    rd = lambda vals: sum(v * d for v, d in zip(vals, discounts)) / sum(discounts)
    raw = [
        tr[0] if tr else 0,
        float(any(th)),
        cr[0] if cr else 0,
        float(ch[0]) if ch else 0,
        float(any(ch)),
        next((1 / (i + 1) for i, h in enumerate(ch) if h), 0),
        rd(cr),
        len(gc & union) / len(gc),
        max(cr, default=0),
        rd(sorted(cr, reverse=True)),
    ]
    assert raw[7] + 1e-12 >= raw[8] and raw[9] + 1e-12 >= raw[6]
    return dict(zip(LABELS, raw))
