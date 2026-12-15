#!/usr/bin/env python3
"""Fit a small RouteLLM MF head to explicitly declared, split-safe supervision.

Inputs are frozen query features and, for the text scorer, frozen model-profile
features aligned to the model catalog. Checkpoint selection uses only the held-out
validation supervision.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.routellm.common import file_sha256, query_id, read_jsonl, write_json


def load_inputs(data_dir, features_path, feature_ids_path, feature_metadata_path, objective):
    import numpy as np

    preparation_path = data_dir / "preparation.json"
    preparation = json.loads(preparation_path.read_text())
    declared = preparation.get("objective", "pairwise")
    if declared != objective:
        raise ValueError("Training objective differs from declared preparation supervision")
    if objective == "pairwise" and not preparation.get("verified_rank_semantics_evidence"):
        raise ValueError("Ordinal ID-list order alone is not verified pairwise preference supervision")
    for name, expected in preparation["outputs_sha256"].items():
        if file_sha256(data_dir / name) != expected:
            raise ValueError("Prepared data changed after its provenance was recorded")
    catalog = json.loads((data_dir / "model_catalog.json").read_text())
    if not catalog or [row["model_id"] for row in catalog] != list(range(len(catalog))):
        raise ValueError("Model catalog must have contiguous explicit integer IDs")
    if len({row["output_token"] for row in catalog}) != len(catalog):
        raise ValueError("Model catalog contains ambiguous benchmark tokens")
    queries = read_jsonl(data_dir / "queries.jsonl")
    by_query = {row["query_id"]: row for row in queries}
    if len(by_query) != len(queries) or any(
        row["query_id"] != query_id(row["query"]) for row in queries
    ):
        raise ValueError("Query IDs are duplicated or do not match their frozen query text")
    features = np.load(features_path, allow_pickle=False, mmap_mode="r")
    identifiers = json.loads(feature_ids_path.read_text())
    if (
        not isinstance(identifiers, list)
        or any(not isinstance(value, str) for value in identifiers)
        or len(set(identifiers)) != len(identifiers)
        or set(identifiers) != set(by_query)
    ):
        raise ValueError("Feature IDs must cover exactly the frozen query set once")
    if (
        features.ndim != 2
        or features.shape[0] != len(identifiers)
        or features.shape[1] < 1
        or features.dtype.kind not in "fiu"
        or not np.isfinite(features).all()
    ):
        raise ValueError("Expected a finite real numeric feature matrix aligned to query IDs")
    feature_metadata = json.loads(feature_metadata_path.read_text())
    if feature_metadata.get("query_input_policy") != "query_only" or feature_metadata.get(
        "queries_sha256"
    ) != file_sha256(data_dir / "queries.jsonl"):
        raise ValueError("Encoder provenance must verify query-only encoding of the frozen query file")
    if feature_metadata.get("matrix_sha256") != file_sha256(features_path) or feature_metadata.get(
        "ids_sha256"
    ) != file_sha256(feature_ids_path):
        raise ValueError("Encoder metadata does not describe the exact feature matrix and ordered IDs")
    for field in ("weights_sha256", "encoder_code_sha256"):
        value = feature_metadata.get(field)
        if (
            not isinstance(value, dict)
            or not value
            or any(not isinstance(digest, str) or len(digest) != 64 for digest in value.values())
        ):
            raise ValueError("Actual frozen encoder weight and code hashes are required")
    suffix = "positives" if objective == "multi_positive_ce" else "preferences"
    examples = {}
    for split in ("train", "validation"):
        rows = read_jsonl(data_dir / f"{split}_{suffix}.jsonl")
        if not rows:
            raise ValueError(
                f"No valid {split} supervision is available; review source semantics/coverage"
            )
        seen = set()
        for row in rows:
            key = row.get("query_id")
            if key not in by_query or by_query[key]["split"] != split:
                raise ValueError("Training/validation supervision crosses the frozen query split")
            if objective == "multi_positive_ce":
                values = row.get("positive_model_ids")
                if (
                    not isinstance(values, list)
                    or not values
                    or len(set(values)) != len(values)
                    or any(
                        not isinstance(value, int) or not 0 <= value < len(catalog) for value in values
                    )
                ):
                    raise ValueError(
                        "Observed positive sets need distinct, catalogued integer model IDs"
                    )
                signature = key
            else:
                first, second, target = row.get("model_a"), row.get("model_b"), row.get("target")
                if (
                    not isinstance(first, int)
                    or not isinstance(second, int)
                    or not 0 <= first < second < len(catalog)
                    or target not in (0, 0.5, 1)
                ):
                    raise ValueError(
                        "Pairwise rows require two distinct model IDs and an explicit win/tie label"
                    )
                signature = key, first, second
            if signature in seen:
                raise ValueError("Duplicate supervision rows would change query weighting")
            seen.add(signature)
        examples[split] = rows
    paths = {
        "preparation": preparation_path,
        "model_catalog": data_dir / "model_catalog.json",
        "queries": data_dir / "queries.jsonl",
        "features": features_path,
        "feature_ids": feature_ids_path,
        "feature_metadata": feature_metadata_path,
        **{split + "_supervision": data_dir / f"{split}_{suffix}.jsonl" for split in examples},
    }
    hashes = {
        name: {"path": str(path.resolve()), "sha256": file_sha256(path)} for name, path in paths.items()
    }
    return catalog, queries, features, identifiers, examples, preparation, feature_metadata, hashes


def load_model_features(path, feature_metadata, catalog_path, num_models):
    import numpy as np

    if (
        feature_metadata.get("feature_family") != "tfidf"
        or feature_metadata.get("model_input_policy") != "model_profile_only"
    ):
        raise ValueError("The text MF scorer requires frozen TF-IDF query and model-profile features")
    digest = file_sha256(path)
    if feature_metadata.get("model_matrix_sha256") != digest or feature_metadata.get(
        "model_catalog_sha256"
    ) != file_sha256(catalog_path):
        raise ValueError("Model feature provenance must match the exact matrix and ordered catalog")
    features = np.load(path, allow_pickle=False, mmap_mode="r")
    if (
        features.ndim != 2
        or features.shape[0] != num_models
        or features.shape[1] < 1
        or features.dtype.kind not in "fiu"
        or not np.isfinite(features).all()
    ):
        raise ValueError("Expected a finite real numeric matrix with one feature row per catalog entry")
    return features, {"path": str(path.resolve()), "sha256": digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--feature-query-ids", type=Path, required=True)
    parser.add_argument("--feature-metadata", type=Path, required=True)
    parser.add_argument(
        "--model-features", type=Path, help="Frozen TF-IDF profile matrix in catalog order"
    )
    parser.add_argument(
        "--text-two-tower", action="store_true", help="Fit the matched text-only CF control"
    )
    parser.add_argument(
        "--score-temperature",
        type=float,
        default=0.07,
        help="Fixed logit scale for the two-tower control",
    )
    parser.add_argument("--objective", choices=["multi_positive_ce", "pairwise"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if (
        min(args.hidden_size, args.epochs, args.batch_size, args.cpu_threads) < 1
        or args.learning_rate <= 0
        or min(args.noise_std, args.weight_decay) < 0
    ):
        parser.error("Training sizes/rates must be positive and regularization nonnegative")
    if args.model_features and args.objective != "multi_positive_ce":
        parser.error("The text MF scorer requires the multi-positive CE objective")
    if args.text_two_tower and (
        not args.model_features
        or not math.isfinite(args.score_temperature)
        or args.score_temperature <= 0
    ):
        parser.error(
            "The two-tower control requires --model-features and a finite positive score temperature"
        )
    catalog, queries, features, identifiers, examples, preparation, feature_metadata, hashes = (
        load_inputs(
            args.data_dir,
            args.features,
            args.feature_query_ids,
            args.feature_metadata,
            args.objective,
        )
    )
    config = {"text_dim": int(features.shape[1]), "hidden_size": args.hidden_size}
    profile_features = None
    if args.model_features:
        profile_features, hashes["model_features"] = load_model_features(
            args.model_features,
            feature_metadata,
            args.data_dir / "model_catalog.json",
            len(catalog),
        )
        config["model_text_dim"] = int(profile_features.shape[1])
        if args.text_two_tower:
            config["score_temperature"] = args.score_temperature
    else:
        if feature_metadata.get("feature_family") == "tfidf":
            parser.error("TF-IDF inputs require --model-features for text-only model scoring")
        config["num_models"] = len(catalog)
    settings = {
        key: getattr(args, key)
        for key in (
            "objective",
            "epochs",
            "batch_size",
            "learning_rate",
            "weight_decay",
            "noise_std",
            "seed",
            "cpu_threads",
        )
    }
    if args.check_inputs:
        print(
            json.dumps(
                {
                    "config": config,
                    "settings": settings,
                    "examples": {split: len(rows) for split, rows in examples.items()},
                    "sources": hashes,
                },
                indent=2,
            )
        )
        return
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Choose a fresh training output directory")
    import numpy as np
    import torch
    from baselines.routellm.model import (
        MatrixFactorization,
        TextMatrixFactorization,
        TextTwoTower,
        multi_positive_loss,
        pairwise_loss,
    )

    torch.set_num_threads(args.cpu_threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    if args.text_two_tower:
        scorer = TextTwoTower
    elif profile_features is not None:
        scorer = TextMatrixFactorization
    else:
        scorer = MatrixFactorization
    model = scorer(**config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    matrix = torch.from_numpy(np.array(features, dtype=np.float32, copy=True))
    profile_matrix = None
    if profile_features is not None:
        profile_matrix = torch.tensor(
            np.array(profile_features, dtype=np.float32, copy=True), device=device
        )
    feature_index = {key: index for index, key in enumerate(identifiers)}
    provenance = {
        "status": "running",
        "method": "RouteLLM-MF (adapted)",
        "config": config,
        "settings": settings,
        "device": str(device),
        "sources": hashes,
        "encoder_provenance": feature_metadata,
        "preference_policy": preparation.get("preference_policy"),
        "positive_policy": preparation.get("positive_policy"),
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
        "code_sha256": {
            name: file_sha256(Path(__file__).parent / name)
            for name in ("train.py", "model.py", "common.py")
        },
        "upstream": json.loads((Path(__file__).parent / "upstream_manifest.json").read_text()),
        "checkpoint_selection": "Minimum held-out validation objective; ties keep the earliest epoch",
    }
    if args.text_two_tower:
        provenance.update(
            method="CF two-tower (TF-IDF, text-only)",
            model_representation="tfidf_profile",
            scorer="text_two_tower",
        )
        provenance["architecture"] = (
            "Three linear layers per tower with ReLU after the first, normalized factors and scaled cosine logits"
        )
        provenance.pop("upstream")
    elif profile_matrix is not None:
        provenance.update(
            method="RouteLLM-MF (TF-IDF, text-only)",
            model_representation="tfidf_profile",
            scorer="text_mf",
        )
        provenance["upstream"]["adaptations"] = [
            "Rank all model profiles with the RouteLLM MF interaction",
            "Use the CF TF-IDF query and model-profile features with shared projections",
            "Train with uniform multi-positive cross entropy on observed positive backbone labels",
        ]
    write_json(args.output_dir / "training_provenance.json", provenance)
    write_json(args.output_dir / "model_catalog.json", catalog)
    generator = random.Random(args.seed)
    history, best_loss, best_epoch = [], math.inf, None

    def batch_loss(rows, training):
        indexes = [feature_index[row["query_id"]] for row in rows]
        batch_features = matrix[indexes].to(device)
        if args.objective == "multi_positive_ce":
            if training and args.noise_std:
                batch_features = batch_features + torch.randn_like(batch_features) * args.noise_std
            if profile_matrix is None:
                scores = model.score_all(batch_features)
            else:
                scores = model.score_all(batch_features, profile_matrix)
            positive_mask = torch.zeros_like(scores, dtype=torch.bool)
            for index, row in enumerate(rows):
                positive_mask[index, row["positive_model_ids"]] = True
            return multi_positive_loss(scores, positive_mask)
        first = torch.tensor([row["model_a"] for row in rows], device=device)
        second = torch.tensor([row["model_b"] for row in rows], device=device)
        targets = torch.tensor([row["target"] for row in rows], dtype=torch.float32, device=device)
        return pairwise_loss(model(first, second, batch_features, noise_std=args.noise_std), targets)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(examples["train"])))
        generator.shuffle(order)
        total = 0.0
        for offset in range(0, len(order), args.batch_size):
            rows = [examples["train"][index] for index in order[offset : offset + args.batch_size]]
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(rows, True)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(rows)
        model.eval()
        validation = 0.0
        with torch.no_grad():
            for offset in range(0, len(examples["validation"]), args.batch_size):
                rows = examples["validation"][offset : offset + args.batch_size]
                validation += float(batch_loss(rows, False)) * len(rows)
        validation /= len(examples["validation"])
        if not math.isfinite(validation):
            raise ValueError("Nonfinite validation loss")
        entry = {"epoch": epoch, "train_loss": total / len(order), "validation_loss": validation}
        history.append(entry)
        if validation < best_loss:
            best_loss, best_epoch = validation, epoch
            temporary = args.output_dir / ".model.pt.tmp"
            torch.save(model.state_dict(), temporary)
            temporary.replace(args.output_dir / "model.pt")
        write_json(args.output_dir / "history.json", history)
        print(json.dumps(entry), flush=True)
    for source in hashes.values():
        if file_sha256(Path(source["path"])) != source["sha256"]:
            raise ValueError("An input changed during training")
    provenance.update(
        status="completed",
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        model_sha256=file_sha256(args.output_dir / "model.pt"),
    )
    write_json(args.output_dir / "training_provenance.json", provenance)


if __name__ == "__main__":
    main()
