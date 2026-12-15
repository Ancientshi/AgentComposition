#!/usr/bin/env python3
"""Offline model rankings with a matched CF Top-10 and fixed six tools."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.routellm.common import file_sha256, normalize, read_jsonl, write_json, write_jsonl
from baselines.toolgen.infer import load_cases
from baselines.baseline1_run_component_retrieve_baseline import (
    parse_cf_llm_candidates,
    parse_semantic_tool_candidates,
)
from baselines.toolgen.prepare import canonical_tool
from evaluation.reference.exp3.evaluate_ranked_recall_baseline1 import clean_tool_token


def tool_mapping(path):
    catalog = json.loads(Path(path).read_text())
    result = {}
    for original in catalog:
        token, key = clean_tool_token(original), canonical_tool(original)
        if not key or token in {"<TOOL_EMPTY>", "<TOOL_SEP>", "<SPECIAL_END>", "<UNK_TOOL>"}:
            continue
        if key in result:
            raise ValueError("Tool catalog has ambiguous canonical aliases")
        result[key] = token
    return result


def normalize_semantic_tools(candidates, catalog):
    selected, changes = [], []
    for candidate in candidates[:6]:
        raw = candidate.get("component") or candidate.get("token")
        key = canonical_tool(raw)
        if key not in catalog:
            raise ValueError("A frozen semantic candidate has no exact canonical catalog identity")
        token = catalog[key]
        if token in selected:
            raise ValueError("Frozen semantic candidates duplicate one exact resource identity")
        selected.append(token)
        if candidate.get("token") != token:
            changes.append(
                {"canonical_id": key, "original_token": candidate.get("token"), "benchmark_token": token}
            )
    return selected, changes


def frozen_retrieval(path, catalog):
    indexed = {}
    for row in read_jsonl(path):
        query = normalize(row.get("query") or row.get("dataset_example", {}).get("query"))
        if not query or query in indexed:
            raise ValueError("Original retrieval cache has an empty or duplicate normalized query")
        if row.get("ok", True) is False:
            indexed[query] = {"error": row.get("error", "Original retrieval failed")}
            continue
        retrieval = row.get("retrieval", {})
        cf = retrieval.get("parsed_cf_llm_candidates")
        if cf is None:
            cf = parse_cf_llm_candidates(retrieval.get("cf_llm_response", {}), limit=10)
        tools = retrieval.get("parsed_semantic_tool_candidates")
        if tools is None:
            response = retrieval.get("semantic_tool_response", retrieval.get("semantic_response", {}))
            tools = parse_semantic_tool_candidates(response, limit=25)
        models = [item["token"] for item in cf[:10]]
        selected, changes = normalize_semantic_tools(tools, catalog)
        if (
            not models
            or len(set(models)) != len(models)
            or len(selected) != 6
            or len(set(selected)) != 6
        ):
            indexed[query] = {
                "error": "Original CF ranking or fixed-six semantic tool pool is incomplete/duplicated"
            }
        else:
            indexed[query] = {"models": models, "tools": selected, "wrapper_normalizations": changes}
    return indexed


def save_run(directory, metadata, predictions):
    metadata_text = json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    prediction_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in predictions
    )
    if directory.exists() and any(directory.iterdir()):
        if (directory / "experiment_metadata.json").read_text() == metadata_text and (
            directory / "predictions.jsonl"
        ).read_text() == prediction_text:
            return
        raise ValueError("Output contains a different or incomplete experiment")
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    try:
        (staging / "experiment_metadata.json").write_text(metadata_text)
        (staging / "predictions.jsonl").write_text(prediction_text)
        if directory.exists():
            directory.rmdir()
        staging.replace(directory)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--feature-query-ids", type=Path, required=True)
    parser.add_argument(
        "--model-features", type=Path, help="Ordered TF-IDF profile matrix for a text-only MF checkpoint"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--retrieval-results", type=Path, required=True)
    parser.add_argument("--tool-catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cf-control-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args()
    import numpy as np
    import torch
    from baselines.routellm.model import MatrixFactorization, TextMatrixFactorization, TextTwoTower

    if args.cpu_threads < 1:
        raise ValueError("CPU thread count must be positive")
    torch.set_num_threads(args.cpu_threads)

    provenance_path = args.checkpoint / "training_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    if (
        provenance.get("status") != "completed"
        or provenance["settings"]["objective"] != "multi_positive_ce"
    ):
        raise ValueError("Inference requires the completed, predeclared positive-CE checkpoint")
    text_only = provenance.get("model_representation") == "tfidf_profile"
    if text_only != (args.model_features is not None):
        raise ValueError("Supply --model-features exactly for a TF-IDF profile checkpoint")
    paths = {
        "features": args.features,
        "feature_ids": args.feature_query_ids,
        "model_catalog": args.data_dir / "model_catalog.json",
        "preparation": args.data_dir / "preparation.json",
    }
    if text_only:
        paths["model_features"] = args.model_features
    for name, path in paths.items():
        if file_sha256(path) != provenance["sources"][name]["sha256"]:
            raise ValueError("Inference data/features differ from the frozen training protocol")
    if file_sha256(args.checkpoint / "model.pt") != provenance["model_sha256"]:
        raise ValueError("Selected MF checkpoint changed")
    preparation = json.loads(paths["preparation"].read_text())
    if file_sha256(args.manifest) != preparation["manifest_sources"]["test"]["sha256"]:
        raise ValueError("Test manifest differs from the original frozen split")
    catalog = json.loads(paths["model_catalog"].read_text())
    if catalog != json.loads((args.checkpoint / "model_catalog.json").read_text()) or len(catalog) < 10:
        raise ValueError("Checkpoint model vocabulary changed or contains fewer than ten models")
    cases = load_cases(args.manifest)
    retrieval = frozen_retrieval(args.retrieval_results, tool_mapping(args.tool_catalog))
    if any(case["query"] not in retrieval for case in cases):
        raise ValueError("Original semantic/CF cache does not cover the complete frozen test set")
    vectors = np.load(args.features, allow_pickle=False, mmap_mode="r")
    identifiers = json.loads(args.feature_query_ids.read_text())
    if len(set(identifiers)) != len(identifiers) or vectors.shape != (
        len(identifiers),
        provenance["config"]["text_dim"],
    ):
        raise ValueError("Query-feature IDs/dimensions differ")
    feature_index = {key: index for index, key in enumerate(identifiers)}
    if any(case["case_id"] not in feature_index for case in cases):
        raise ValueError("Frozen test query features are missing")
    scorer = provenance.get("scorer", "text_mf") if text_only else "id_mf"
    model_class = {
        "id_mf": MatrixFactorization,
        "text_mf": TextMatrixFactorization,
        "text_two_tower": TextTwoTower,
    }[scorer]
    model = model_class(**provenance["config"])
    model.load_state_dict(
        torch.load(args.checkpoint / "model.pt", map_location="cpu", weights_only=True), strict=True
    )
    model.eval().to(args.device)
    if text_only:
        frozen_cases = [retrieval[case["query"]] for case in cases]
        if any("error" in cached or len(cached["models"]) != 10 for cached in frozen_cases):
            raise ValueError(
                "The aligned comparison requires a complete frozen CF Top10 and six tools for each case"
            )
        catalog_tokens = {entry["output_token"] for entry in catalog}
        if any(not set(cached["models"]).issubset(catalog_tokens) for cached in frozen_cases):
            raise ValueError(
                "The frozen CF ranking contains a model outside the shared candidate catalog"
            )
        model_vectors = np.load(args.model_features, allow_pickle=False, mmap_mode="r")
        if (
            model_vectors.shape != (len(catalog), provenance["config"]["model_text_dim"])
            or not np.isfinite(model_vectors).all()
        ):
            raise ValueError("Model profiles must form a finite TF-IDF matrix aligned to the catalog")
        indices = [feature_index[case["case_id"]] for case in cases]
        query_features = torch.tensor(vectors[indices], dtype=torch.float32, device=args.device)
        model_features = torch.tensor(model_vectors, dtype=torch.float32, device=args.device)
        with torch.inference_mode():
            text_scores = model.score_all(query_features, model_features).cpu().tolist()

    records, controls = [], []
    for case_index, case in enumerate(cases):
        record = {**case, "ok": False, "by_tool_count": {"6": {"results": [], "tool_tokens": []}}}
        control = copy.deepcopy(record)
        cached = retrieval[case["query"]]
        try:
            if "error" in cached:
                raise ValueError(cached["error"])
            record["tool_wrapper_normalizations"] = control["tool_wrapper_normalizations"] = cached[
                "wrapper_normalizations"
            ]

            def configurations(models):
                return [
                    {"rank": rank, "llm_token": token, "tool_tokens": list(cached["tools"])}
                    for rank, token in enumerate(models, 1)
                ]

            control.update(
                ok=True, results=configurations(cached["models"]), cf_model_ranking=cached["models"]
            )
            control["by_tool_count"]["6"] = {
                "results": control["results"],
                "tool_tokens": cached["tools"],
            }
            if text_only:
                scores = text_scores[case_index]
            else:
                features = torch.tensor(
                    np.array(vectors[feature_index[case["case_id"]]], dtype=np.float32),
                    device=args.device,
                ).unsqueeze(0)
                with torch.inference_mode():
                    scores = model.score_all(features).squeeze(0).cpu().tolist()
            if not all(np.isfinite(scores)):
                raise ValueError("The model returned a nonfinite ranking score")
            ranking = sorted(
                range(len(catalog)), key=lambda index: (-scores[index], catalog[index]["output_token"])
            )
            tokens = [catalog[index]["output_token"] for index in ranking[:10]]
            model_ranking = [
                {"token": catalog[index]["output_token"], "score": scores[index]} for index in ranking
            ]
            if not text_only:
                for item, index in zip(model_ranking, ranking):
                    item["model_id"] = index
            record.update(ok=True, results=configurations(tokens), model_ranking=model_ranking)
            record["by_tool_count"]["6"] = {"results": record["results"], "tool_tokens": cached["tools"]}
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
            if not control["ok"]:
                control["error"] = record["error"]
        records.append(record)
        controls.append(control)
    base = {
        "split": "test",
        "tool_only": False,
        "tool_counts": [6],
        "num_cases": len(cases),
        "expected_case_ids": [case["case_id"] for case in cases],
        "selection_sha256": None,
        "cases_manifest_sha256": file_sha256(args.manifest),
    }
    protocol = {
        "tool_budget": 6,
        "model_topk": 10,
        "tool_policy": "Same original semantic top6 for MF and cached CF",
        "cpu_threads": args.cpu_threads,
        "retrieval_results_sha256": file_sha256(args.retrieval_results),
        "model_calls_to_external_apis": 0,
        "tool_catalog_sha256": file_sha256(args.tool_catalog),
        "tool_format_policy": "Exact canonical resource identity joined to existing catalog spelling; no fuzzy or reference-informed repair",
        "inference_code_sha256": file_sha256(Path(__file__)),
    }
    model_protocol = {
        **protocol,
        "backbone_policy": "Model score descending, token spelling breaks ties",
        "objective": "multi_positive_ce",
        "training_provenance_sha256": file_sha256(provenance_path),
        "checkpoint_sha256": provenance["model_sha256"],
        "features_sha256": file_sha256(args.features),
        "model_catalog_sha256": file_sha256(paths["model_catalog"]),
    }
    if text_only:
        scorer_name = "Adapted MF" if scorer == "text_mf" else "Text-only CF two-tower"
        model_protocol.update(
            model_features_sha256=provenance["sources"]["model_features"]["sha256"],
            model_representation="tfidf_profile",
            scorer=scorer,
            candidate_count=len(catalog),
            candidate_policy=preparation["model_vocabulary_policy"],
            preparation_sha256=provenance["sources"]["preparation"]["sha256"],
            training_settings=provenance["settings"],
            scope=f"{scorer_name} ranks the shared CF candidate catalog from TF-IDF query and model-profile "
            "text and uses multi-positive recommendation loss. The evaluation measures model and "
            "bundle recommendation against existing test references.",
        )
    save_run(
        args.output_dir, {**base, "method": provenance["method"], "protocol": model_protocol}, records
    )
    save_run(
        args.cf_control_dir,
        {
            **base,
            "method": "Component-Ret6 reconstructed",
            "protocol": {
                **protocol,
                "backbone_policy": "Original frozen CF Top10 in original order; no model rerun",
            },
        },
        controls,
    )
    print(
        json.dumps(
            {"n": len(cases), "failed": sum(not row["ok"] for row in records), "external_model_calls": 0}
        )
    )


if __name__ == "__main__":
    main()
