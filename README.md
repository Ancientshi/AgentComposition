# AgentComposition

**What Does an Agent Need? Bundle-Aware Agent Resource Composition**

Given a task and a resource catalog, the generator proposes combinations of a language model, tools and skills. An optional critic ranks the completed configurations.

## Inspect an execution

Open [online_runs.csv](results/online_runs.csv) to find a query, its available tools and the order of recorded events. To see arguments, observations, answers and scores, open [viewer.html](scripts/viewer.html) locally and select the JSONL files in [records/traces](records/traces/). Start with `table14_agentselect_online.jsonl` and search for `e109`.

To create a single offline HTML file instead, run `python scripts/view_traces.py`. The [coverage table](results/trace_coverage.csv) shows which experiments have step logs. Simulator outputs, native execution and validation events are labeled separately.

## Check the results

From the repository root, run the following command with Python 3.11 or later. It uses only the standard library and works offline.

```bash
python scripts/rebuild.py --check
```

This checks the links between traces and scores, rebuilds 19 CSVs in a temporary directory and compares them with [results](results/). To update the CSVs after changing the [records](records/), run `python scripts/rebuild.py`.

| Experiment | Results from records |
| --- | --- |
| Reference recovery | [AgentSelect](results/table02_agentselect.csv) · [SkillsBench](results/table03_skillsbench.csv) |
| AgentSelect-Exec | [Top choice](results/figure02_top1.csv) · [Ranking](results/figure02_ranking.csv) · [Token usage](results/table05_tokens.csv) |
| Transfer and decoding | [BFCL and SWE](results/table04_transfer.csv) · [Few-shot learning](results/figure03_learning.csv) · [Validity](results/table10_validity.csv) |
| Online execution | [SkillsBench](results/table12_skillsbench_online.csv) · [AgentSelect](results/table14_agentselect_online.csv) · [Top ten](results/figure07_agentselect_ranks.csv) |
| Official runs and case study | [SkillsBench ranking](results/table13_skillsbench_official.csv) · [Bundle effects](results/figure08_bundle.csv) |

**AgentSelect split.** The archived generator saw 556 of the 629 test queries during training. The [reconstructed split](results/agentselect_split.csv) keeps all 629 test queries and separates training and validation. The historical scores still describe the old checkpoint. See the [coverage notes](results/README.md) for sample counts and the distinction between run summaries and [paper values](results/reported/).

## Use the AgentSelect data

The [public dataset](agentselect/) includes 5,022 training, 627 validation and 629 test queries. It preserves the split membership and masks potentially sensitive text. [Training and evaluation instructions](agentselect/README.md) explain how to unpack the tokenized examples and choose a scoring protocol. The public prompts use an offline lexical retriever. The archived results predate this data release.

## Try the code

```bash
cd code
python -m agentcomposition.predict --example
python -m agentcomposition --list
python -m agentcomposition generator_sft
```

These commands check a synthetic example, list recipes and preview a training command. The [code guide](code/README.md) covers prediction, scoring and training. The [split guide](code/training/generator/README.md) explains how to rebuild the 629-query partition from the original source files. The release excludes model weights, unfiltered source data, system prompts, raw API traffic and caches.
