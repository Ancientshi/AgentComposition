# AgentSelect data

This public edition preserves the seed-42 split membership, configuration counts and test order. Sensitive strings and URLs have been masked. Local query IDs replace source IDs. Tool identifiers containing an IP address use a consistent alias. See the [split report](split_report.json) for the source and public assignment digests.

| Split | Queries | Configurations | Input |
| --- | ---: | ---: | --- |
| Train | 5,022 | 12,180 | [Training queries and labels](train.jsonl) |
| Validation | 627 | 1,507 | [Validation queries and labels](valid.jsonl) |
| Test | 629 | 1,514 | [Ordered manifest](test_manifest.frozen.jsonl) · [Prediction inputs](test_inputs.jsonl) |

## Check the data

Run from the repository root with Python 3.11 or later. The [SFT archive](sft.zip) contains the tokenized train and validation files. Extraction uses about 435 MiB. These checks require no model or GPU.

```bash
python -m zipfile -e agentselect/sft.zip agentselect
cd code
PYTHONPATH=. python training/generator/train_sft.py --data_dir ../agentselect --preflight_only
python -m agentcomposition.predict --input ../agentselect/test_inputs.jsonl
```

Only use training queries to build a retrieval history. The prepared prompts use TF–IDF neighbors from training and static resource profiles. Training excludes the current query from its neighbors and adds missing reference resources to its candidate set. Validation and test retrieval use no reference labels. Validation retains every example and flags candidate coverage in `target_in_candidates`. The [preparation report](preparation_report.json) records coverage, lengths and SHA-256 digests.

## Score predictions

Feed only `test_inputs.jsonl` to the [predictor](../code/README.md). Match predictions by `query_id` to either [one archived reference per query](test_references_single.jsonl) or [all references](test_references.jsonl). Report the chosen protocol. Each line of a reference file contains a list of acceptable configurations.

The [training guide](../code/training/generator/README.md) explains fresh training and reconstruction from source. Text masking and lexical retrieval change the model inputs. The [historical results](../results/README.md) were obtained before this public edition was prepared.
