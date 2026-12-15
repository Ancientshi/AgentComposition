"""RouteLLM's query-conditioned matrix-factorization scorer with local features.

The historical scorer follows RouteLLM's model-ID embeddings and optional
pairwise objective. The text scorer retains its interaction, with a shared
projection of model profiles. Both consume frozen, locally encoded features.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class MatrixFactorization(nn.Module):
    def __init__(self, num_models: int, text_dim: int = 768, hidden_size: int = 128):
        super().__init__()
        if min(num_models, text_dim, hidden_size) < 1:
            raise ValueError("Model count and feature dimensions must be positive")
        self.P = nn.Embedding(num_models, hidden_size)
        self.text_proj = nn.Linear(text_dim, hidden_size, bias=False)
        self.classifier = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, winners, losers, query_features, noise_std: float = 0.05):
        """Return native Bradley–Terry logits for observed winner/loser pairs."""
        if noise_std < 0:
            raise ValueError("Query-feature noise must be nonnegative")
        features = query_features
        if self.training and noise_std:
            features = features + torch.randn_like(features) * noise_std
        query_embedding = self.text_proj(features)
        winning = F.normalize(self.P(winners), p=2, dim=-1)
        losing = F.normalize(self.P(losers), p=2, dim=-1)
        return self.classifier((winning - losing) * query_embedding).squeeze(-1)

    def score_all(self, query_features):
        """Score every learned model ID; descending scores give the full ranking."""
        model_embeddings = F.normalize(self.P.weight, p=2, dim=-1)
        query_embedding = self.text_proj(query_features)
        weighted_query = query_embedding * self.classifier.weight.squeeze(0)
        return weighted_query @ model_embeddings.T


class TextMatrixFactorization(nn.Module):
    """MF interaction between TF-IDF query and model-profile factors."""

    def __init__(self, text_dim: int, model_text_dim: int, hidden_size: int = 128):
        super().__init__()
        if min(text_dim, model_text_dim, hidden_size) < 1:
            raise ValueError("Feature dimensions must be positive")
        self.text_proj = nn.Linear(text_dim, hidden_size, bias=False)
        self.model_proj = nn.Linear(model_text_dim, hidden_size, bias=False)
        self.classifier = nn.Linear(hidden_size, 1, bias=False)

    def score_all(self, query_features, model_features):
        query_embedding = self.text_proj(query_features)
        model_embeddings = F.normalize(self.model_proj(model_features), p=2, dim=-1)
        weighted_query = query_embedding * self.classifier.weight.squeeze(0)
        return weighted_query @ model_embeddings.T


class TextTwoTower(nn.Module):
    """Text-only CF tower architecture with temperature-scaled cosine logits."""

    def __init__(
        self, text_dim: int, model_text_dim: int, hidden_size: int = 128, score_temperature: float = 0.07
    ):
        super().__init__()
        if min(text_dim, model_text_dim, hidden_size) < 1:
            raise ValueError("Feature dimensions must be positive")
        if not math.isfinite(score_temperature) or score_temperature <= 0:
            raise ValueError("Score temperature must be finite and positive")
        self.query_tower = self._tower(text_dim, hidden_size)
        self.model_tower = self._tower(model_text_dim, hidden_size)
        self.score_temperature = score_temperature

    @staticmethod
    def _tower(input_size, hidden_size):
        layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.Linear(hidden_size, hidden_size),
        )
        for layer in layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        return layers

    def score_all(self, query_features, model_features):
        query_embedding = F.normalize(self.query_tower(query_features), p=2, dim=-1)
        model_embeddings = F.normalize(self.model_tower(model_features), p=2, dim=-1)
        return (query_embedding @ model_embeddings.T) / self.score_temperature


def pairwise_loss(logits, targets=None):
    """Binary cross entropy; optional explicit0.5 targets extend it to known ties."""
    if targets is None:
        targets = torch.ones_like(logits)
    return F.binary_cross_entropy_with_logits(logits, targets)


def multi_positive_loss(scores, positive_mask):
    """Task adaptation: uniformly supervise observed positive model identities.

    Other model IDs participate in the recommendation softmax denominator;
    their absence from the positive set is not an observed execution failure.
    """
    if positive_mask.shape != scores.shape or torch.any(positive_mask.sum(dim=-1) <= 0):
        raise ValueError("Each query needs a nonempty positive model set")
    targets = positive_mask.to(scores.dtype)
    targets = targets / targets.sum(dim=-1, keepdim=True)
    return -(targets * F.log_softmax(scores, dim=-1)).sum(dim=-1).mean()
