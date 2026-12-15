# AgentSelect with 629 fixed test queries

Run from `code/` with Python 3.11 or later. The public [split summary](../../../results/agentselect_split.csv) and [anonymous assignments](../../../records/agentselect_split.csv) can be checked offline. The [public data guide](../../../agentselect/README.md) describes masking, tokenization and scoring.

## Check a prepared directory

For the public data, unpack the two training files once. These checks need no model weights.

```bash
DATA=../agentselect
python -m zipfile -e "$DATA/sft.zip" "$DATA"
PYTHONPATH=. python training/generator/train_sft.py --data_dir "$DATA" --preflight_only
python -m agentcomposition.predict --input "$DATA/test_inputs.jsonl"
```

## Rebuild from source

Skip this section for the packaged data. This path reconstructs the original unmasked assignment. Supply the original V10 train, validation and fixed-100 files in `V10`. Set `EVAL` to the archived Table 2 directory containing the 629-query manifest and its separate single-target file. Choose a new output directory.

```bash
DATA=datasets/AgentSelect_629
python training/generator/prepare_629.py \
  --train "$V10/sft_train.jsonl" --valid "$V10/sft_valid.jsonl" \
  --old-test "$V10/test_manifest.frozen.jsonl" \
  --manifest "$EVAL/sample_manifest.jsonl" --single "$EVAL/test_manifest.jsonl" \
  --output "$DATA"
```

The script checks source fingerprints, removes five placeholder backbones and one empty configuration, then groups queries by text and linked source IDs. It stratifies by tool count with seed 42 and checks the archived assignment digest and test order. The resulting `train.jsonl` and `valid.jsonl` contain one query with all its reference configurations per line. Use these files to build a new retriever.

To prepare an offline baseline, set `CATALOG` to the 5 November 2026 AgentSelect ZIP containing `Dataset/llms.jsonl` and `Dataset/tools.jsonl`. Set `BASE_MODEL` to a local Meta-Llama-3-8B directory.

```bash
python -m pip install tokenizers==0.22.1
python training/generator/encode_629.py --data-dir "$DATA" \
  --catalog "$CATALOG" --tokenizer "$BASE_MODEL/tokenizer.json"
```

This baseline uses TF–IDF neighbors from training and a static tool catalog. It excludes the current query from its neighbors and adds missing reference resources only to training candidates. Validation retains every reference, even when retrieval misses a component. Check `target_in_candidates` and `preparation_report.json` for coverage. The paper used learned retrieval. The offline baseline changes the prompts and requires a new evaluation.

## Train and evaluate

After installing the [training dependencies](../../requirements-training.txt), start a fresh four-GPU run with the base model. Use a new output directory.

```bash
PYTHONPATH=. python -m torch.distributed.run --nproc_per_node 4 \
  training/generator/train_sft.py --data_dir "$DATA" \
  --model_name "$BASE_MODEL" --output_dir checkpoints/agentselect_629
```

Use `test_inputs.jsonl` for [prediction](../../README.md). Reserve `test_references_single.jsonl` for the archived single-reference protocol or `test_references.jsonl` for all 1,514 references. Report these protocols separately. Check the training sources of any learned retriever or critic before using it with this partition.
