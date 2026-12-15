"""Execution-outcome adapter for an unchanged Combined critic."""

import hashlib

import torch
from torch import nn


VERSION = "qt-execution-transfer-v1"


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ExecutionHead(nn.Module):
    def __init__(self, embedding_size):
        super().__init__()
        self.register_buffer("embedding_mean", torch.zeros(embedding_size))
        self.register_buffer("embedding_scale", torch.ones(embedding_size))
        self.register_buffer("score_mean", torch.zeros(()))
        self.register_buffer("score_scale", torch.ones(()))
        self.log_slope = nn.Parameter(torch.zeros(()))
        self.intercept = nn.Parameter(torch.zeros(()))
        self.residual = nn.Linear(embedding_size, 1, bias=False)
        nn.init.zeros_(self.residual.weight)

    def calibrated(self, score):
        slope = self.log_slope.clamp(-8, 5).exp()
        return self.intercept + slope * (score - self.score_mean) / self.score_scale

    def forward(self, embedding, score):
        standardized = (embedding - self.embedding_mean) / self.embedding_scale
        return self.calibrated(score) + self.residual(standardized).squeeze(-1)


class ExecutionCritic(nn.Module):
    def __init__(self, base, head):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.head = head

    def forward(self, batch):
        embedding = self.base.encode(batch)
        score = self.base.scorer(embedding).squeeze(-1)
        return self.head(embedding, score)


def load_execution_head(path, base_checkpoint):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != VERSION or state["base_sha256"] != file_sha256(base_checkpoint):
        raise ValueError("Execution adapter requires the exact Combined checkpoint it was fitted on")
    head = ExecutionHead(state["embedding_size"])
    head.load_state_dict(state["head"], strict=True)
    return head, state["epoch"]
