# Running AgentComposition

Run commands from this directory with Python 3.11 or later. See the [repository guide](../README.md) to check the published CSVs and the [AgentSelect data guide](../agentselect/README.md) for the packaged training and evaluation inputs.

## Inspect an input

```bash
python -m agentcomposition.predict --example > queries.jsonl
python -m agentcomposition.predict --input queries.jsonl
```

The example is synthetic. Each line has a unique `query_id`, a `query` and a retrieval `context`. The context lists candidate backbones, historical tool bundles, individual tools and evidence. Use the literal identifiers in your catalog. The preflight checks the input structure without loading a model.

## Generate and score configurations

Install dependencies in a virtual environment. The model commands require local model files and suitable GPU memory. Set `BASE_MODEL` to the base model directory and `EASYREC_MODEL` to the critic encoder directory if they differ from the [defaults](agentcomposition/paths.py).

```bash
python -m pip install -r requirements-training.txt
python -m agentcomposition.predict --input queries.jsonl \
  --model-dir checkpoints/generative_v10_compact \
  --base-model checkpoints/base/Meta-Llama-3-8B \
  --output outputs/predictions.jsonl --execute
```

The default generator uses beam bounds 1–2, a retain ratio of 0.4, five proposals, a six-tool limit and ten final slots. Use a fresh output filename for each run.

| Option | Effect |
| --- | --- |
| `--mode generator` | Rank completed candidates by mean generator log probability. |
| `--mode critic` | Rank by the raw critic score. |
| `--mode fusion` | Combine normalized generator and critic scores with the tool-count penalty. |
| `--cartesian` | Rescore each tool order with up to ten retrieved backbones. |
| `--cartesian --backbone-order generator --max-tools 10` | Select the ten backbones by generator score for a SkillsBench-style inventory. |

For either critic mode, start `python -m agentcomposition critic_serve --execute` in another terminal and pass `--critic-url http://127.0.0.1:8015` to the prediction command. The default service loads the Stage 2 checkpoint. Use `--execute -- --checkpoint-dir checkpoints/bundle_critic_execution` to serve a Stage 3 checkpoint. The [record notes](../results/README.md) explain which historical policies match the tables.

To evaluate your predictions, supply a separate `references.jsonl` with one row per query. The following example illustrates the schema.

```json
{"query_id":"demo","references":[{"llm":"<LLM_A>","tools":["<<Rail&&Departures>>"]}]}
```

```bash
python -m agentcomposition.evaluate --predictions outputs/predictions.jsonl --references references.jsonl
```

The evaluator prints a CSV row of eight percentage metrics. It checks query coverage, matches one reference at a time and gives missing or repeated ranks zero credit.

## Train with your data

For the 5,022 / 627 / 629 AgentSelect split, follow the [generator split guide](training/generator/README.md). It has its own output directory and a CPU-only data check. The general recipes below prepare a separate split from earlier inputs.

```bash
python -m agentcomposition --list
python -m agentcomposition generator_prepare
python -m agentcomposition critic_stage3_train
```

Each recipe previews its required inputs and command. Add `--execute` to run it. Inspect [configs](configs/) for paths and launch settings. The generator recipe uses four processes by default.

1. **Generator.** Supply `datasets/PartII` and `datasets/PartIII` with `{agents,questions,rankings}/merge.json`, the input rows `datasets/generative_v9_sft/sft_{train,valid}_PartII.jsonl` and `datasets/test_manifest.jsonl` with `sample_id`, `qid` and `query`. Use the full evaluation manifest for exclusion. Run `generator_prepare` then `generator_sft`.
2. **Teacher and reference supervision.** Run `critic_stage1_prepare`, `critic_stage1_label`, `critic_stage1_encode`, `critic_stage1_train`, `critic_stage2_prepare` and `critic_stage2_train` in order. The teacher step sends cases to `OPENAI_BASE_URL` and can incur charges. Set `OPENAI_API_KEY` in the environment if required. The Stage 2 trainer always saves the last epoch and writes `best_critic.pt` only when its validation criteria pass.
3. **Execution feedback.** Supply `datasets/critic_stage3/{train,dev,test_inputs}.jsonl` in the [Stage 3 schema](training/critic/stage3/train.py). Run `python -m agentcomposition critic_stage3_train --execute -- --check-data` to check the splits without training. Training requires a Stage 2 checkpoint and a BF16-capable CUDA device.

## Experiment code

The [EasyRec integration](models/easyrec/) and [collaborative filtering code](retrieval/agent_rec/) support retrieval and ranking. The diffusion adapters require separately supplied upstream implementations. Check the applicable upstream licenses and notices before redistributing third-party code, models or data.

[Retrieval](retrieval/) and [data preparation](data_preparation/) construct contexts. [Baselines](baselines/), [transfer](experiments/transfer/), [SkillsBench](experiments/skillsbench_reverse_split/) and [few-shot training](experiments/fewshot/) contain the research scripts. Use `python -m pip install -r requirements-experiments.txt` for the additional common packages. For direct script calls, set `PYTHONPATH` to this directory. Individual experiments also need their dataset manifests, original catalogs and, for some comparisons, archived candidate pools or upstream code. AnyTool and ToolGen use external checkouts. DDBC expects its upstream `noise_schedule.py` under `baselines/ddbc/upstream/`. Some optional training paths use DeepSpeed or FlagEmbedding.

The [online runner](experiments/online/run.py) checks user-supplied `inputs/<panel>/{queries,jobs,inventory}.json` under `experiments/online/`. Use `python experiments/online/run.py --help` to list panels. Real execution requires configured model endpoints, the native bridge for AgentSelect and separate Docker runtime assets and verifiers for SkillsBench. Keep service credentials in the environment. Online execution sends requests and may incur charges.
