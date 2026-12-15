#!/usr/bin/env python3
"""Build catalog-only AnyTool categories from existing EasyRec API vectors.

Vectors must be an explicitly ordered numeric NumPy array. The accompanying
JSON file must list one resource identifier per vector row. No task queries,
reference configurations, model calls, or serialized Python objects are read.

The script normalizes API vectors, averages them within each service, normalizes
the service centroids, and clusters uncategorized services with seeded KMeans.
Existing consistent service categories are retained. All APIs of a service stay
together. Deterministic representative names and descriptions label the groups.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baselines.anytool.prepare import parse_resources
from baselines.anytool.upstream import file_sha256
from baselines.toolgen.prepare import canonical_tool


def load_vectors(vector_path, ids_path, array_key):
    import numpy as np

    source = np.load(vector_path, allow_pickle=False, mmap_mode="r")
    if isinstance(source, np.lib.npyio.NpzFile):
        if not array_key or array_key not in source.files:
            source.close()
            raise ValueError("An NPZ source requires an explicit existing --array-key")
        vectors = source[array_key]
        source.close()
    else:
        if array_key:
            raise ValueError("--array-key applies only to NPZ sources")
        vectors = source
    identifiers = json.loads(ids_path.read_text(encoding="utf-8"))
    if not isinstance(identifiers, list) or any(not isinstance(value, str) for value in identifiers):
        raise ValueError("Vector IDs must be an ordered JSON list of strings")
    if vectors.ndim != 2 or vectors.shape[0] != len(identifiers) or vectors.shape[1] < 1:
        raise ValueError("Vector rows must match the ordered ID list and have positive dimension")
    if not np.issubdtype(vectors.dtype, np.number) or np.issubdtype(vectors.dtype, np.complexfloating):
        raise ValueError("Vectors must have a real numeric NumPy dtype")
    by_id = {}
    ignored_special_ids = 0
    for index, identifier in enumerate(identifiers):
        canonical_id = canonical_tool(identifier)
        if not canonical_id:
            ignored_special_ids += 1
            continue
        if canonical_id in by_id:
            raise ValueError(f"Vector IDs have ambiguous canonical aliases: {canonical_id!r}")
        by_id[canonical_id] = index
    return vectors, by_id, ignored_special_ids


def service_vectors(resources, vectors, vector_index):
    import numpy as np

    grouped = defaultdict(list)
    for resource in resources:
        grouped[resource["tool_name"]].append(resource)
    services = []
    centroids = []
    representatives = {}
    retained_categories = {}
    for service_name, apis in sorted(grouped.items()):
        indices = [vector_index[api["resource_id"]] for api in apis]
        matrix = np.asarray(vectors[indices], dtype=np.float32)
        if not np.isfinite(matrix).all():
            raise ValueError(f"Nonfinite EasyRec vector for service {service_name!r}")
        norms = np.linalg.norm(matrix, axis=1)
        if np.any(norms <= 1e-12):
            raise ValueError(f"Zero EasyRec vector for service {service_name!r}")
        matrix = matrix / norms[:, None]
        centroid = matrix.mean(axis=0)
        centroid_norm = np.linalg.norm(centroid)
        if centroid_norm <= 1e-12:
            raise ValueError(f"API vectors cancel to a zero centroid for service {service_name!r}")
        centroid = centroid / centroid_norm
        service_categories = {api["catalog_category"] for api in apis if api["catalog_category"]}
        if len(service_categories) > 1:
            raise ValueError(
                f"Service {service_name!r} has conflicting native categories: {sorted(service_categories)}"
            )
        if service_categories:
            retained_categories[service_name] = next(iter(service_categories))
        similarities = matrix @ centroid
        representative_index = min(
            range(len(apis)), key=lambda index: (-float(similarities[index]), apis[index]["resource_id"])
        )
        representatives[service_name] = apis[representative_index]
        services.append(service_name)
        centroids.append(centroid)
    return services, np.asarray(centroids, dtype=np.float32), representatives, retained_categories


def category_representatives(
    service_names, service_matrix, service_indices, center, representatives, count
):
    import numpy as np

    center = center / max(float(np.linalg.norm(center)), 1e-12)
    ranked = sorted(
        service_indices,
        key=lambda index: (-float(service_matrix[index] @ center), service_names[index]),
    )
    return [representatives[service_names[index]] for index in ranked[:count]]


def group_categories(services, matrix, representatives, retained, target_categories, seed, n_init):
    import numpy as np
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits

    assigned = dict(retained)
    native_groups = defaultdict(list)
    unassigned = []
    for index, service in enumerate(services):
        if service in retained:
            native_groups[retained[service]].append(index)
        else:
            unassigned.append(index)
    groups = []
    for category, indices in sorted(native_groups.items()):
        center = matrix[indices].mean(axis=0)
        groups.append((category, indices, center, "catalog_metadata"))
    kmeans_metadata = {"requested_new_clusters": 0, "occupied_new_clusters": 0}
    if unassigned:
        clusters = min(len(unassigned), max(1, target_categories - len(native_groups)))
        model = KMeans(
            n_clusters=clusters, random_state=seed, n_init=n_init, max_iter=300, algorithm="lloyd"
        )
        # The seed and single-thread fit make repeated construction deterministic
        # within the recorded NumPy and scikit-learn environment.
        with threadpool_limits(limits=1):
            labels = model.fit_predict(matrix[unassigned])
        new_groups = defaultdict(list)
        for service_index, label in zip(unassigned, labels.tolist()):
            new_groups[label].append(service_index)
        ordered = sorted(
            new_groups, key=lambda label: min(services[index] for index in new_groups[label])
        )
        for group_number, label in enumerate(ordered, 1):
            indices = new_groups[label]
            center = model.cluster_centers_[label]
            examples = category_representatives(services, matrix, indices, center, representatives, 3)
            names = [example["tool_name"][:64] for example in examples]
            category = f"EasyRec group {group_number:02d} | " + " / ".join(names)
            if category in native_groups:
                raise ValueError(f"Generated category collides with an existing category: {category!r}")
            for index in indices:
                assigned[services[index]] = category
            groups.append((category, indices, center, "easyrec_service_centroid_kmeans"))
        kmeans_metadata = {
            "requested_new_clusters": clusters,
            "occupied_new_clusters": len(new_groups),
            "inertia": float(model.inertia_),
            "iterations": int(model.n_iter_),
        }
    descriptions = {}
    details = []
    for category, indices, center, source in groups:
        examples = category_representatives(services, matrix, indices, center, representatives, 5)
        descriptions[category] = "\n".join(
            f"{api['tool_name']} / {api['api_name']}: "
            + " ".join((api["api_description"] or api["tool_description"]).split())[:180]
            for api in examples
        )
        details.append(
            {
                "category_name": category,
                "source": source,
                "services": sorted(services[index] for index in indices),
                "representative_apis": [
                    {
                        key: api[key]
                        for key in ("resource_id", "tool_name", "api_name", "api_description")
                    }
                    for api in examples
                ],
            }
        )
    if set(assigned) != set(services):
        raise ValueError("Category construction left an unassigned service")
    return assigned, descriptions, details, kmeans_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument(
        "--vectors", type=Path, required=True, help="Numeric NPY or explicitly keyed NPZ API vectors"
    )
    parser.add_argument(
        "--vector-ids", type=Path, required=True, help="Ordered JSON list of vector resource IDs"
    )
    parser.add_argument("--array-key", help="Required array name for an NPZ source")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--categories",
        type=int,
        default=49,
        help="Target total category count, retaining native categories",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument(
        "--placeholder-id",
        action="append",
        default=[],
        help="Acknowledge an excluded structural sentinel, e.g. EMPTY; it remains non-selectable",
    )
    args = parser.parse_args()
    if args.categories < 1 or args.n_init < 1:
        parser.error("Category count and KMeans initializations must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Output directory is nonempty; choose a fresh directory")
    source_paths = {"catalog": args.catalog, "vectors": args.vectors, "vector_ids": args.vector_ids}
    sources = {
        name: {"path": str(path.resolve()), "sha256": file_sha256(path)}
        for name, path in source_paths.items()
    }
    raw_catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    resources = parse_resources(raw_catalog, description_limit=300)
    vectors, vector_index, ignored_special_ids = load_vectors(
        args.vectors, args.vector_ids, args.array_key
    )
    placeholder_ids = {canonical_tool(value) for value in args.placeholder_id}
    catalog_ids = {canonical_tool(value) for value in raw_catalog}
    if "" in placeholder_ids or not placeholder_ids.issubset(catalog_ids):
        raise ValueError("Every --placeholder-id must identify an explicit catalog resource")
    parsed_ids = {resource["resource_id"] for resource in resources}
    excluded_placeholder_ids = placeholder_ids - parsed_ids
    if placeholder_ids & parsed_ids:
        raise ValueError(
            "--placeholder-id may acknowledge only a structural sentinel excluded by parse_resources"
        )
    excluded_placeholders = [
        {"original_name": name, "resource_id": canonical_tool(name), "metadata": metadata}
        for name, metadata in sorted(raw_catalog.items())
        if canonical_tool(name) not in parsed_ids
    ]
    if not resources:
        raise ValueError("The catalog must contain functional APIs with EasyRec vectors")
    missing = sorted(
        resource["resource_id"] for resource in resources if resource["resource_id"] not in vector_index
    )
    if missing:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "missing_vector_ids.json").write_text(
            json.dumps(
                {"count": len(missing), "resource_ids": missing, "sources": sources},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise ValueError(
            f"Missing EasyRec vectors for {len(missing)} catalog APIs. See {args.output_dir / 'missing_vector_ids.json'}"
        )
    services, matrix, representatives, retained = service_vectors(resources, vectors, vector_index)
    categories, descriptions, details, kmeans = group_categories(
        services,
        matrix,
        representatives,
        retained,
        args.categories,
        args.seed,
        args.n_init,
    )
    mapping = {resource["resource_id"]: categories[resource["tool_name"]] for resource in resources}
    if len(mapping) != len(resources):
        raise ValueError("Category mapping lost canonical resource IDs")
    for name, path in source_paths.items():
        if file_sha256(path) != sources[name]["sha256"]:
            raise ValueError(f"Source changed during clustering: {name}")
    import numpy as np
    import sklearn

    report = {
        "schema_version": "agentselect-anytool-easyrec-categories-v1",
        "sources": sources,
        "algorithm": "L2-normalized API vectors averaged per service, L2-normalized service centroids, KMeans on unassigned services",
        "settings": {
            "target_categories": args.categories,
            "seed": args.seed,
            "n_init": args.n_init,
            "fit_threads": 1,
        },
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "excluded_structural_placeholders": excluded_placeholders,
        "counts": {
            "catalog_entries": len(raw_catalog),
            "resources": len(resources),
            "covered_resources": len(mapping),
            "services": len(services),
            "functional_services": len(services),
            "excluded_structural_placeholders": len(excluded_placeholders),
            "acknowledged_placeholder_ids": sorted(placeholder_ids),
            "excluded_structural_placeholder_ids": sorted(excluded_placeholder_ids),
            "retained_category_services": len(retained),
            "categories": len(descriptions),
            "vector_rows": int(vectors.shape[0]),
            "vector_dimension": int(vectors.shape[1]),
            "unused_vector_ids": len(set(vector_index) - set(mapping)),
            "ignored_special_vector_ids": ignored_special_ids,
            "resources_per_category": dict(sorted(Counter(mapping.values()).items())),
        },
        "kmeans": kmeans,
        "label_policy": "Catalog identifiers and EasyRec API vectors only. No task queries, reference labels, or GPT calls.",
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{args.output_dir.name}.", dir=args.output_dir.parent))
    try:
        for name, value in [
            ("category_map.json", mapping),
            ("category_descriptions.json", descriptions),
            ("clusters.json", details),
        ]:
            (staging / name).write_text(
                json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        report["outputs_sha256"] = {
            name: file_sha256(staging / name)
            for name in ("category_map.json", "category_descriptions.json", "clusters.json")
        }
        (staging / "clustering_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if args.output_dir.exists():
            args.output_dir.rmdir()
        staging.replace(args.output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
