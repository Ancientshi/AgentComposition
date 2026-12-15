#!/usr/bin/env python3
"""Build a query-independent category/service/API hierarchy from AgentSelect tools.

Category priority is catalog metadata, an explicit mapping, an exact ToolBench
service-name match, then the recorded fallback category. A catalog-only semantic
clustering map can be supplied as category-map. No query or label is accepted.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.toolgen.prepare import canonical_tool, metadata_text
from evaluation.reference.exp3.evaluate_ranked_recall_baseline1 import clean_tool_token
from baselines.anytool.client import write_json
from baselines.anytool.upstream import file_sha256


def category_value(metadata):
    for field in ("category_name", "category", "categories"):
        value = metadata.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list):
            categories = sorted(item.strip() for item in value if isinstance(item, str) and item.strip())
            if categories:
                return categories[0]
    return None


def parameter_names(value):
    if isinstance(value, dict):
        return sorted(value)
    if not isinstance(value, list):
        return []
    names = [item.get("name") if isinstance(item, dict) else item for item in value]
    return list(dict.fromkeys(str(name) for name in names if name))


def toolbench_categories(directory):
    matches = defaultdict(set)
    if directory is None:
        return {}, {}
    source_hashes = {}
    for path in sorted(Path(directory).glob("*/*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        name = data.get("tool_name") or data.get("name")
        if isinstance(name, str) and name.strip():
            matches[name.strip().casefold()].add(path.parent.name)
            source_hashes[str(path.resolve())] = file_sha256(path)
    return {
        name: next(iter(categories)) for name, categories in matches.items() if len(categories) == 1
    }, source_hashes


def parse_resources(raw, description_limit):
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Catalog must be a nonempty Tools/merge.json object")
    resources = []
    seen = set()
    for original_name, value in sorted(raw.items()):
        resource_id = canonical_tool(original_name)
        output_token = clean_tool_token(original_name)
        if not resource_id or output_token in {
            "<TOOL_EMPTY>",
            "<TOOL_SEP>",
            "<SPECIAL_END>",
            "<UNK_TOOL>",
        }:
            continue
        if resource_id in seen:
            raise ValueError(f"Catalog has ambiguous canonical aliases: {resource_id}")
        seen.add(resource_id)
        metadata = value if isinstance(value, dict) else {"description": value}
        documentation = metadata.get("documentation")
        documentation = documentation if isinstance(documentation, dict) else {}
        if "&&" in resource_id:
            tool_name, api_name = resource_id.split("&&", 1)
        else:
            tool_name = metadata.get("class_name") or resource_id
            api_name = metadata.get("api_name") or resource_id
        description = metadata.get("description", "")
        tool_description = (
            description[0] if isinstance(description, list) and description else description
        )
        description_text = metadata_text(description)
        service_and_endpoint = re.split(
            r"\bapi\s+name\s*:", description_text, maxsplit=1, flags=re.IGNORECASE
        )
        if len(service_and_endpoint) == 2:
            tool_description = service_and_endpoint[0].strip()
        endpoint_description = re.split(
            r"\bapi\s+description\s*:\s*", description_text, maxsplit=1, flags=re.IGNORECASE
        )
        fallback_description = (
            endpoint_description[1].strip() if len(endpoint_description) == 2 else description
        )
        api_description = (
            documentation.get("description") or metadata.get("api_description") or fallback_description
        )
        resources.append(
            {
                "resource_id": resource_id,
                "original_name": original_name,
                "output_token": output_token,
                "tool_name": str(tool_name),
                "api_name": str(api_name),
                "original_api_name": str(api_name),
                "tool_description": metadata_text(tool_description)[:4096],
                "api_description": metadata_text(api_description)[:description_limit],
                "required_parameters": parameter_names(
                    documentation.get("required_parameters", documentation.get("required", []))
                ),
                "optional_parameters": parameter_names(
                    documentation.get("optional_parameters", documentation.get("optional", []))
                ),
                "parameter_metadata": documentation.get("parameters")
                or metadata.get("parsed_input_params")
                or metadata.get("arguments")
                or {},
                "catalog_category": category_value(metadata),
            }
        )
    paths = Counter((resource["tool_name"], resource["api_name"]) for resource in resources)
    used_names = set(paths)
    for resource in resources:
        if paths[(resource["tool_name"], resource["api_name"])] < 2:
            continue
        counter = 0
        while True:
            identity = (
                resource["resource_id"] if counter == 0 else f"{resource['resource_id']}\0{counter}"
            )
            suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
            display_name = f"{resource['original_api_name']} [{suffix}]"
            key = (resource["tool_name"], display_name)
            if key not in used_names:
                used_names.add(key)
                resource["api_name"] = display_name
                break
            counter += 1
    return resources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--category-map",
        type=Path,
        help="JSON object keyed by original resource ID, canonical ID, or service name",
    )
    parser.add_argument(
        "--category-descriptions", type=Path, help="Catalog-only descriptions keyed by category name"
    )
    parser.add_argument(
        "--toolbench-root",
        type=Path,
        help="Directory whose category subdirectories contain ToolBench service JSONs",
    )
    parser.add_argument("--fallback-category", default="Uncategorized")
    parser.add_argument("--api-description-chars", type=int, default=100)
    args = parser.parse_args()
    if args.api_description_chars < 1 or not args.fallback_category.strip():
        parser.error("Description limit must be positive; fallback category must be nonempty")
    if (args.output_dir / "hierarchy.json").exists():
        raise ValueError("Hierarchy already exists; use a fresh output directory")
    source_hash = file_sha256(args.catalog)
    raw = json.loads(args.catalog.read_text(encoding="utf-8"))
    resources = parse_resources(raw, args.api_description_chars)
    overrides = json.loads(args.category_map.read_text(encoding="utf-8")) if args.category_map else {}
    if not isinstance(overrides, dict) or any(
        not isinstance(value, str) or not value.strip() for value in overrides.values()
    ):
        raise ValueError("Category map must contain nonempty category strings")
    category_descriptions = (
        json.loads(args.category_descriptions.read_text(encoding="utf-8"))
        if args.category_descriptions
        else {}
    )
    if not isinstance(category_descriptions, dict) or any(
        not isinstance(value, str) for value in category_descriptions.values()
    ):
        raise ValueError("Category descriptions must map category names to strings")
    exact, toolbench_hashes = toolbench_categories(args.toolbench_root)
    for resource in resources:
        category, source = resource["catalog_category"], "catalog_metadata"
        if category is None:
            category = next(
                (
                    overrides[key]
                    for key in (
                        resource["original_name"],
                        resource["resource_id"],
                        resource["tool_name"],
                    )
                    if key in overrides
                ),
                None,
            )
            source = "explicit_mapping"
        if category is None:
            category, source = (
                exact.get(resource["tool_name"].strip().casefold()),
                "exact_toolbench_service",
            )
        resource["category_name"] = category
        resource["category_source"] = source if category else "unresolved"
    hierarchy = {}
    for resource in resources:
        if resource["category_name"] is None:
            resource["category_name"] = args.fallback_category
            resource["category_source"] = "explicit_fallback"
        category = hierarchy.setdefault(resource["category_name"], {})
        tool = category.setdefault(
            resource["tool_name"], {"description": resource["tool_description"], "api_list": []}
        )
        if any(api["name"] == resource["api_name"] for api in tool["api_list"]):
            raise ValueError(f"Hierarchy has an ambiguous API path: {resource['resource_id']}")
        tool["api_list"].append(
            {
                "name": resource["api_name"],
                "description": resource["api_description"],
                "original_api_name": resource["original_api_name"],
                "required_parameters": resource["required_parameters"],
                "optional_parameters": resource["optional_parameters"],
                "parameter_metadata": resource["parameter_metadata"],
                "resource_id": resource["resource_id"],
                "output_token": resource["output_token"],
            }
        )
    if file_sha256(args.catalog) != source_hash:
        raise ValueError("Source catalog changed during hierarchy construction")
    report = {
        "schema_version": "agentselect-anytool-hierarchy-v1",
        "source_catalog": {"path": str(args.catalog.resolve()), "sha256": source_hash},
        "category_map_sha256": file_sha256(args.category_map) if args.category_map else None,
        "category_descriptions_sha256": file_sha256(args.category_descriptions)
        if args.category_descriptions
        else None,
        "toolbench_source_sha256": toolbench_hashes,
        "fallback_category": args.fallback_category,
        "description_limits": {"api": args.api_description_chars, "tool": 4096},
        "counts": {
            "catalog_entries": len(raw),
            "resources": len(resources),
            "categories": len(hierarchy),
            "excluded_structural_placeholders": len(raw) - len(resources),
            "services": sum(len(tools) for tools in hierarchy.values()),
            "category_source_resources": dict(
                Counter(resource["category_source"] for resource in resources)
            ),
        },
        "api_display_name_disambiguations": [
            {key: resource[key] for key in ("resource_id", "tool_name", "original_api_name", "api_name")}
            for resource in resources
            if resource["original_api_name"] != resource["api_name"]
        ],
        "nonselectable_structural_resources": [
            {
                "original_name": name,
                "metadata": raw[name],
                "reason": "Reserved nonfunctional control placeholder",
            }
            for name in sorted(set(raw) - {resource["original_name"] for resource in resources})
        ],
        "label_policy": "Catalog-only hierarchy; no task queries or reference configurations used",
    }
    write_json(
        args.output_dir / "hierarchy.json",
        {
            "categories": hierarchy,
            "resources": resources,
            "category_descriptions": {
                category: category_descriptions.get(category, "") for category in hierarchy
            },
        },
    )
    report["hierarchy_sha256"] = file_sha256(args.output_dir / "hierarchy.json")
    write_json(args.output_dir / "preparation.json", report)
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
