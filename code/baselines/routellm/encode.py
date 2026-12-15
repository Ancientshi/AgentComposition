#!/usr/bin/env python3
"""Encode frozen query text locally with the exact EasyRec RoBERTa+CLS-MLP weights.

The explicit compatibility module avoids legacy Hugging Face decorator imports.
Its computation matches Easyrec.encode: RoBERTa last-hidden CLS, dense+tanh,
then the normalization used by Easyrec.inference. No encoder parameter is fitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.routellm.common import file_sha256, query_id, read_jsonl, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--original-encoder-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()
    if min(args.batch_size, args.max_length, args.cpu_threads) < 1:
        parser.error("Encoding budgets must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Choose a fresh encoder output directory")
    import numpy as np
    import torch
    from torch import nn
    from transformers import AutoTokenizer, RobertaConfig, RobertaModel
    from safetensors.torch import load_file
    import transformers

    torch.set_num_threads(args.cpu_threads)
    queries = read_jsonl(args.queries)
    identifiers = [row["query_id"] for row in queries]
    if (
        not queries
        or len(set(identifiers)) != len(identifiers)
        or any(row["query_id"] != query_id(row["query"]) for row in queries)
    ):
        raise ValueError("Frozen queries need unique, exact normalized-query hashes")
    weights_path = args.model_dir / "model.safetensors"
    if not weights_path.is_file():
        raise ValueError("Expected the explicit, locally available EasyRec model.safetensors")
    files = [
        path
        for path in args.model_dir.iterdir()
        if path.is_file()
        and path.name
        in {
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "merges.txt",
            "vocab.json",
            "special_tokens_map.json",
        }
    ]
    original_hashes = {
        str(path.resolve()): file_sha256(path)
        for path in files + [args.queries, args.original_encoder_source]
    }
    config = RobertaConfig.from_pretrained(args.model_dir, local_files_only=True)
    if config.model_type != "roberta" or getattr(config, "pooler_type", None) != "cls":
        raise ValueError("This compatibility loader requires the actual EasyRec RoBERTa CLS checkpoint")
    if args.max_length > config.max_position_embeddings - 2:
        raise ValueError("Encoding budget exceeds the checkpoint's RoBERTa position limit")
    config._attn_implementation = "eager"

    class FrozenEasyRec(nn.Module):
        def __init__(self):
            super().__init__()
            self.roberta = RobertaModel(config, add_pooling_layer=False)
            self.mlp = nn.Module()
            self.mlp.dense = nn.Linear(config.hidden_size, config.hidden_size)

        def forward(self, input_ids, attention_mask):
            hidden = self.roberta(
                input_ids=input_ids, attention_mask=attention_mask, return_dict=True
            ).last_hidden_state[:, 0]
            return nn.functional.normalize(torch.tanh(self.mlp.dense(hidden)).float(), p=2, dim=-1)

    model = FrozenEasyRec()
    state = load_file(str(weights_path), device="cpu")
    expected = set(model.state_dict())
    missing = expected - set(state)
    ignored = set(state) - expected
    allowed_buffers = {"roberta.embeddings.position_ids", "roberta.embeddings.token_type_ids"}
    unexpected = {
        key for key in ignored if not key.startswith("lm_head.") and key not in allowed_buffers
    }
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint compatibility mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    model.load_state_dict({key: state[key] for key in expected}, strict=True)
    del state
    model.requires_grad_(False).eval().to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    encoded = []
    with torch.inference_mode():
        for start in range(0, len(queries), args.batch_size):
            batch = tokenizer(
                [row["query"] for row in queries[start : start + args.batch_size]],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            values = model(
                input_ids=batch["input_ids"].to(args.device),
                attention_mask=batch["attention_mask"].to(args.device),
            )
            if not torch.isfinite(values).all():
                raise ValueError("Nonfinite query features")
            encoded.append(values.cpu().numpy())
            print(
                json.dumps(
                    {"encoded": min(start + args.batch_size, len(queries)), "total": len(queries)}
                ),
                flush=True,
            )
    matrix = np.concatenate(encoded).astype(np.float32)
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=2e-5):
        raise ValueError("Query vectors are not finite unit vectors")
    for path, expected_hash in original_hashes.items():
        if file_sha256(path) != expected_hash:
            raise ValueError("A frozen model/query/code input changed during encoding")
    metadata = {
        "query_input_policy": "query_only",
        "queries_sha256": file_sha256(args.queries),
        "model_dir": str(args.model_dir.resolve()),
        "weight_count": sum(p.numel() for p in model.parameters()),
        "weights_sha256": {weights_path.name: file_sha256(weights_path)},
        "encoder_code_sha256": {
            "compatibility_encoder": file_sha256(Path(__file__)),
            "original_easyrec": file_sha256(args.original_encoder_source),
        },
        "model_files_sha256": {path.name: original_hashes[str(path.resolve())] for path in files},
        "pooling": "last_hidden_state[:,0] -> checkpoint mlp.dense -> tanh -> L2 normalization",
        "frozen": True,
        "dtype": "float32",
        "attention": "eager",
        "max_length": args.max_length,
        "truncation": True,
        "batch_size": args.batch_size,
        "device": args.device,
        "dimensions": list(matrix.shape),
        "ignored_unused_checkpoint_keys": sorted(ignored),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
        "model_calls_to_external_apis": 0,
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{args.output_dir.name}.", dir=args.output_dir.parent))
    try:
        np.save(staging / "query_vectors.npy", matrix, allow_pickle=False)
        write_json(staging / "query_vector_ids.json", identifiers)
        metadata["matrix_sha256"] = file_sha256(staging / "query_vectors.npy")
        metadata["ids_sha256"] = file_sha256(staging / "query_vector_ids.json")
        write_json(staging / "encoder_metadata.json", metadata)
        if args.output_dir.exists():
            args.output_dir.rmdir()
        staging.replace(args.output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


if __name__ == "__main__":
    main()
