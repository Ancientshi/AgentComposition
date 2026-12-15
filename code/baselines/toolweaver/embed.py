#!/usr/bin/env python3
"""Encode catalog documentation with the paper's all-mpnet-base-v2 encoder."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

from common import VERSION, sha, write_json


def run(args):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    catalog_path = args.data_dir / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    output = args.data_dir / "document_embeddings.npy"
    if output.exists() or output.with_suffix(".json").exists():
        raise ValueError("Preserve earlier semantic embeddings; choose a fresh data directory")
    encoder_path = Path(args.encoder_model)
    if (encoder_path / "refs/main").is_file():
        revision = (encoder_path / "refs/main").read_text().strip()
        encoder_path = encoder_path / "snapshots" / revision
    tokenizer = AutoTokenizer.from_pretrained(
        str(encoder_path), local_files_only=not args.allow_download
    )
    model = (
        AutoModel.from_pretrained(str(encoder_path), local_files_only=not args.allow_download)
        .to(args.device)
        .eval()
    )
    chunks = []
    # MPNet's published Sentence-Transformers model uses attention-masked mean
    # pooling + L2 normalization and a 384-token limit. Using AutoModel also
    # works with caches that omit the Sentence-Transformers pooling config.
    with torch.inference_mode():
        for offset in range(0, len(catalog), args.batch_size):
            encoded = tokenizer(
                [row["documentation"] for row in catalog[offset : offset + args.batch_size]],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(args.device) for key, value in encoded.items()}
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            chunks.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
            print(
                json.dumps(
                    {
                        "encoded_documents": min(offset + args.batch_size, len(catalog)),
                        "total_documents": len(catalog),
                    }
                ),
                flush=True,
            )
    vectors = np.concatenate(chunks)
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(catalog) or not np.isfinite(vectors).all():
        raise ValueError("Semantic encoder returned incomplete or nonfinite catalog embeddings")
    np.save(output, vectors, allow_pickle=False)
    encoder_files = (
        {
            str(path.relative_to(encoder_path)): sha(path)
            for path in sorted(encoder_path.rglob("*"))
            if path.is_file()
        }
        if encoder_path.is_dir()
        else {}
    )
    write_json(
        output.with_suffix(".json"),
        {
            "version": VERSION,
            "encoder_model": str(args.encoder_model),
            "encoder_file_sha256": encoder_files,
            "transformers_version": transformers.__version__,
            "catalog_sha256": sha(catalog_path),
            "embeddings_sha256": sha(output),
            "shape": list(vectors.shape),
            "dtype": "float32",
            "encoder_max_seq_length": args.max_length,
            "normalization": "attention-masked mean + L2, published all-mpnet-base-v2 pooling",
            "encoder_path": str(encoder_path),
            "embedder_sha256": sha(Path(__file__)),
            "catalog_documents_only": True,
            "query_or_target_text_used": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--encoder-model", required=True, help="Local sentence-transformers/all-mpnet-base-v2 checkpoint"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--allow-download", action="store_true")
    run(parser.parse_args())
