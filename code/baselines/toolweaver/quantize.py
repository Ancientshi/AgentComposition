#!/usr/bin/env python3
"""Collaborative RQ-VAE and collision-free hierarchical code export.

The autoencoder and residual straight-through quantization follow the pinned
official implementation. Graph regularization is on the summed quantized
representation (paper Eq.6), rather than the official code's per-level average.
Its ordered-pair sum is divided by minibatch_size**2, as in official training.
No validation or test examples are read by tokenizer training or export.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

from common import (
    PAPER_URL,
    UPSTREAM_COMMIT,
    VERSION,
    code_token,
    fresh_directory,
    sha,
    validate_codes,
    write_json,
)


def make_model(input_dim, sizes, latent_dim, hidden, beta, sinkhorn_epsilon=0.01, sinkhorn_iters=50):
    import torch
    from torch import nn
    from torch.nn import functional as F

    def mlp(dimensions):
        layers = []
        for index, (left, right) in enumerate(zip(dimensions, dimensions[1:])):
            linear = nn.Linear(left, right)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if index < len(dimensions) - 2:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    class RQVAE(nn.Module):
        def __init__(self):
            super().__init__()
            dimensions = [input_dim] + list(hidden) + [latent_dim]
            self.encoder = mlp(dimensions)
            self.decoder = mlp(dimensions[::-1])
            self.codebooks = nn.ModuleList([nn.Embedding(size, latent_dim) for size in sizes])
            for codebook in self.codebooks:
                nn.init.uniform_(
                    codebook.weight, -1.0 / codebook.num_embeddings, 1.0 / codebook.num_embeddings
                )

        def quantize(self, z):
            residual = z
            total_st = torch.zeros_like(z)
            total_raw = torch.zeros_like(z)
            losses, indices = [], []
            for level, codebook in enumerate(self.codebooks):
                distances = (
                    residual.square().sum(-1, keepdim=True)
                    + codebook.weight.square().sum(-1).unsqueeze(0)
                    - 2 * residual @ codebook.weight.T
                )
                if self.training and level == len(self.codebooks) - 1 and sinkhorn_epsilon > 0:
                    # Paper Eq.8-9: balanced soft assignment on the final
                    # codebook; stop-gradient indices are its rowwise argmax.
                    with torch.no_grad():
                        span = (distances.max() - distances.min()).clamp_min(1e-8)
                        log_mass = -(distances.detach().double() - distances.min()) / (
                            span * sinkhorn_epsilon
                        )
                        for _ in range(sinkhorn_iters):
                            log_mass -= torch.logsumexp(log_mass, dim=1, keepdim=True)
                            log_mass -= math.log(len(distances))
                            log_mass -= torch.logsumexp(log_mass, dim=0, keepdim=True)
                            log_mass -= math.log(codebook.num_embeddings)
                        index = log_mass.argmax(-1)
                else:
                    index = distances.argmin(-1)
                raw = codebook(index)
                losses.append(
                    F.mse_loss(raw, residual.detach()) + beta * F.mse_loss(raw.detach(), residual)
                )
                straight_through = residual + (raw - residual).detach()
                residual = residual - straight_through
                total_st = total_st + straight_through
                total_raw = total_raw + raw
                indices.append(index)
            return total_st, total_raw, torch.stack(losses).mean(), torch.stack(indices, -1)

        def forward(self, x):
            z = self.encoder(x)
            quantized, raw, loss, indices = self.quantize(z)
            return self.decoder(quantized), raw, loss, indices

    return RQVAE()


def kmeans(data, size, iterations, chunk_size):
    """Full-catalog Lloyd iterations; unused centers retain their old location."""
    import torch

    if len(data) < size:
        raise ValueError("Codebook size exceeds catalog size; declare a smaller codebook for a toy run")
    centers = data[torch.randperm(len(data), device=data.device)[:size]].clone()
    for _ in range(iterations):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(size, device=data.device)
        for chunk in data.split(chunk_size):
            ids = torch.cdist(chunk, centers).argmin(-1)
            sums.index_add_(0, ids, chunk)
            counts.index_add_(0, ids, torch.ones(len(chunk), device=data.device))
        active = counts > 0
        updated = centers.clone()
        updated[active] = sums[active] / counts[active, None]
        delta = (centers - updated).square().mean().item()
        centers = updated
        if delta < 1e-8:
            break
    return centers


def all_codes(model, vectors, batch_size, device):
    import torch

    result = []
    with torch.inference_mode():
        for offset in range(0, len(vectors), batch_size):
            x = torch.from_numpy(vectors[offset : offset + batch_size]).to(device)
            result.extend(model.quantize(model.encoder(x))[3].cpu().tolist())
    return result


def train(args):
    import numpy as np
    import torch
    from torch.nn import functional as F

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    catalog_path = args.data_dir / "catalog.json"
    graph_path = args.data_dir / "co_usage_graph.json"
    embeddings_path = args.data_dir / "document_embeddings.npy"
    catalog = json.loads(catalog_path.read_text())
    graph = json.loads(graph_path.read_text())
    embedding_meta = json.loads(embeddings_path.with_suffix(".json").read_text())
    if embedding_meta["catalog_sha256"] != sha(catalog_path) or embedding_meta[
        "embeddings_sha256"
    ] != sha(embeddings_path):
        raise ValueError("Embedding/catalog provenance changed")
    if graph.get("validation_or_test_targets_used") is not False or graph["catalog_size"] != len(
        catalog
    ):
        raise ValueError("Require the train-only co-usage graph for this catalog")
    vectors = np.load(embeddings_path, allow_pickle=False)
    if len(vectors) != len(catalog) or not np.isfinite(vectors).all():
        raise ValueError("Incomplete or nonfinite semantic representations")
    fresh_directory(args.output_dir)
    device = torch.device(args.device)
    model = make_model(
        vectors.shape[1],
        args.codebook_sizes,
        args.latent_dim,
        args.hidden,
        args.beta,
        args.sinkhorn_epsilon,
        args.sinkhorn_iters,
    ).to(device)
    with torch.no_grad():
        residual = torch.cat(
            [
                model.encoder(torch.from_numpy(vectors[i : i + args.batch_size]).to(device))
                for i in range(0, len(vectors), args.batch_size)
            ]
        )
        for codebook in model.codebooks:
            centers = kmeans(residual, codebook.num_embeddings, args.kmeans_iters, args.batch_size)
            codebook.weight.copy_(centers)
            residual -= centers[torch.cdist(residual, centers).argmin(-1)]
    edge_u = torch.tensor([row[0] for row in graph["edges"]], dtype=torch.long, device=device)
    edge_v = torch.tensor([row[1] for row in graph["edges"]], dtype=torch.long, device=device)
    edge_weights = torch.tensor([row[2] for row in graph["edges"]], dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    config = {
        "input_dim": int(vectors.shape[1]),
        "sizes": args.codebook_sizes,
        "latent_dim": args.latent_dim,
        "hidden": args.hidden,
        "beta": args.beta,
        "sinkhorn_epsilon": args.sinkhorn_epsilon,
        "sinkhorn_iters": args.sinkhorn_iters,
    }
    provenance = {
        "version": VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "paper": PAPER_URL,
        "catalog_sha256": sha(catalog_path),
        "co_usage_graph_sha256": sha(graph_path),
        "embeddings_sha256": sha(embeddings_path),
        "preparation_sha256": sha(args.data_dir / "preparation.json"),
        "training_bundles_sha256": sha(args.data_dir / "training_bundles.jsonl"),
        "tokenizer_trainer_sha256": sha(Path(__file__)),
        "model_config": config,
        "settings": {
            key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
        },
        "graph_objective": "paper Eq.6 on summed raw quantized vectors; ordered-pair sum / batch_size**2",
        "selection": "minimum training-catalog nearest-code collision count, then training objective",
        "validation_and_test_targets_used": False,
        "status": "running",
    }
    write_json(args.output_dir / "tokenizer_provenance.json", provenance)
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(vectors))
        sums = {key: 0.0 for key in ("loss", "reconstruction", "quantization", "graph")}
        batches = 0
        rate = args.learning_rate * min(1.0, epoch / max(args.warmup_epochs, 1))
        for group in optimizer.param_groups:
            group["lr"] = rate
        for indexes_cpu in order.split(args.batch_size):
            indexes = indexes_cpu.to(device)
            x = torch.from_numpy(vectors[indexes_cpu.numpy()]).to(device)
            out, raw, quantization, _ = model(x)
            reconstruction = F.mse_loss(out, x)
            inverse = torch.full((len(vectors),), -1, dtype=torch.long, device=device)
            inverse[indexes] = torch.arange(len(indexes), device=device)
            local_u, local_v = inverse[edge_u], inverse[edge_v]
            included = (local_u >= 0) & (local_v >= 0)
            if included.any():
                distance = (raw[local_u[included]] - raw[local_v[included]]).square().sum(-1)
                collaboration = 2 * (edge_weights[included] * distance).sum() / len(indexes) ** 2
            else:
                collaboration = raw.sum() * 0.0
            loss = reconstruction + quantization + args.graph_lambda * collaboration
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite tokenizer objective in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            for key, value in zip(sums, (loss, reconstruction, quantization, collaboration)):
                sums[key] += value.detach().item()
            batches += 1
        summary = {key: value / batches for key, value in sums.items()}
        summary.update(epoch=epoch, learning_rate=rate)
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            codes = all_codes(model, vectors, args.batch_size, device)
            collisions = len(codes) - len({tuple(row) for row in codes})
            criterion = collisions, summary["loss"]
            summary["colliding_tools"] = collisions
            if best is None or criterion < best:
                best = criterion
                torch.save(
                    {
                        "model_config": config,
                        "state_dict": model.state_dict(),
                        "epoch": epoch,
                        "summary": summary,
                        "provenance": provenance,
                    },
                    args.output_dir / "best_tokenizer.pt",
                )
        with (args.output_dir / "training_log.jsonl").open("a") as log:
            log.write(json.dumps(summary) + "\n")
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            print(json.dumps(summary), flush=True)
            write_json(args.output_dir / "status.json", summary)
    provenance.update(
        status="completed",
        best_collision_count=best[0],
        best_training_loss=best[1],
        checkpoint_sha256=sha(args.output_dir / "best_tokenizer.pt"),
    )
    write_json(args.output_dir / "tokenizer_provenance.json", provenance)


def sinkhorn(cost, epsilon, iterations):
    """Stable log-space balanced transport; returns sample-to-code log mass."""
    import numpy as np
    from scipy.special import logsumexp

    span = max(float(cost.max() - cost.min()), 1e-8)
    log_q = -(cost - cost.min()) / (span * epsilon)
    rows, columns = cost.shape
    for _ in range(iterations):
        log_q -= logsumexp(log_q, axis=1, keepdims=True)
        log_q -= np.log(rows)
        log_q -= logsumexp(log_q, axis=0, keepdims=True)
        log_q -= np.log(columns)
    return log_q


def export(args):
    import numpy as np
    import torch
    from scipy.optimize import linear_sum_assignment

    catalog_path = args.data_dir / "catalog.json"
    embeddings_path = args.data_dir / "document_embeddings.npy"
    catalog = json.loads(catalog_path.read_text())
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    provenance = checkpoint["provenance"]
    for key, path in [
        ("catalog_sha256", catalog_path),
        ("embeddings_sha256", embeddings_path),
        ("co_usage_graph_sha256", args.data_dir / "co_usage_graph.json"),
    ]:
        if provenance[key] != sha(path):
            raise ValueError("Tokenizer export source differs from the trained tokenizer")
    config = checkpoint["model_config"]
    model = make_model(
        config["input_dim"], config["sizes"], config["latent_dim"], config["hidden"], config["beta"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(args.device).eval()
    vectors = np.load(embeddings_path, allow_pickle=False)
    codes = all_codes(model, vectors, args.batch_size, args.device)
    before = len(codes) - len({tuple(row) for row in codes})
    prefixes = defaultdict(list)
    for index, code in enumerate(codes):
        prefixes[tuple(code[:-1])].append(index)
    repaired_groups = 0
    with torch.inference_mode():
        for prefix, indexes in prefixes.items():
            if len({codes[index][-1] for index in indexes}) == len(indexes):
                continue
            if len(indexes) > config["sizes"][-1]:
                raise ValueError(
                    "A prefix group exceeds the final codebook capacity; increase a declared codebook size"
                )
            residual = model.encoder(torch.from_numpy(vectors[indexes]).to(args.device))
            for level, index in enumerate(prefix):
                residual -= model.codebooks[level].weight[index]
            costs = (
                torch.cdist(residual, model.codebooks[-1].weight)
                .square()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            log_mass = sinkhorn(costs, args.sinkhorn_epsilon, args.sinkhorn_iters)
            # Unlike row-wise argmax, this rectangular assignment guarantees
            # injectivity within a prefix. A tiny cost term breaks numeric ties.
            row_indexes, columns = linear_sum_assignment(-log_mass + 1e-10 * costs)
            for row_index, last_code in zip(row_indexes, columns):
                codes[indexes[int(row_index)]][-1] = int(last_code)
            repaired_groups += 1
    result = {
        "version": VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "catalog_sha256": sha(catalog_path),
        "tokenizer_checkpoint_sha256": sha(args.checkpoint),
        "codebook_sizes": config["sizes"],
        "code_length": len(config["sizes"]),
        "nearest_code_collision_count": before,
        "repaired_prefix_groups": repaired_groups,
        "collision_policy": "nearest RQ codes; colliding prefix groups use final-level Sinkhorn + injective linear assignment",
        "collision_policy_adaptation": "Official exporter can leave collisions; injective assignment ensures reversible executable IDs without suffix tokens",
        "sinkhorn_epsilon": args.sinkhorn_epsilon,
        "sinkhorn_iters": args.sinkhorn_iters,
        "exporter_sha256": sha(Path(__file__)),
        "tools": [],
    }
    for row, code in zip(catalog, codes):
        result["tools"].append(
            {
                "canonical_id": row["canonical_id"],
                "output_token": row["output_token"],
                "code_indices": code,
                "code_tokens": [code_token(level, value) for level, value in enumerate(code)],
            }
        )
    validate_codes(result, catalog)
    destination = args.output or args.data_dir / "tool_codes.json"
    if destination.exists():
        raise ValueError("Preserve the earlier code map; choose a fresh output")
    write_json(destination, result)
    print(
        json.dumps(
            {
                "tools": len(codes),
                "collisions_before": before,
                "collisions_after": 0,
                "repaired_prefix_groups": repaired_groups,
                "code_map_sha256": sha(destination),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--data-dir", type=Path, required=True)
    training.add_argument("--output-dir", type=Path, required=True)
    training.add_argument("--device", default="cuda")
    training.add_argument("--codebook-sizes", type=int, nargs="+", default=[1024, 1024])
    training.add_argument("--latent-dim", type=int, default=64)
    training.add_argument("--hidden", type=int, nargs="+", default=[1024, 512, 256, 128])
    training.add_argument("--beta", type=float, default=0.25)
    training.add_argument("--graph-lambda", type=float, default=1.0)
    training.add_argument("--learning-rate", type=float, default=1e-5)
    training.add_argument("--batch-size", type=int, default=5096)
    training.add_argument("--epochs", type=int, default=5000)
    training.add_argument("--warmup-epochs", type=int, default=50)
    training.add_argument("--eval-every", type=int, default=50)
    training.add_argument("--kmeans-iters", type=int, default=100)
    training.add_argument("--sinkhorn-epsilon", type=float, default=0.01)
    training.add_argument("--sinkhorn-iters", type=int, default=50)
    training.add_argument("--seed", type=int, default=2024)
    exporting = sub.add_parser("export")
    exporting.add_argument("--data-dir", type=Path, required=True)
    exporting.add_argument("--checkpoint", type=Path, required=True)
    exporting.add_argument("--output", type=Path)
    exporting.add_argument("--device", default="cuda")
    exporting.add_argument("--batch-size", type=int, default=1024)
    exporting.add_argument("--sinkhorn-epsilon", type=float, default=0.01)
    exporting.add_argument("--sinkhorn-iters", type=int, default=50)
    args = parser.parse_args()
    if args.command == "train":
        if (
            min(
                args.epochs,
                args.batch_size,
                args.eval_every,
                args.kmeans_iters,
                args.latent_dim,
                *args.codebook_sizes,
            )
            < 1
        ):
            parser.error("All training sizes and iteration counts must be positive")
        train(args)
    else:
        if args.sinkhorn_epsilon <= 0 or min(args.sinkhorn_iters, args.batch_size) < 1:
            parser.error("Sinkhorn epsilon and iteration/batch counts must be positive")
        export(args)
