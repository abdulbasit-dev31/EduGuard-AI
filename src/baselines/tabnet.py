"""TabNet with shared GLUs, sparse feature masks and a decision head."""

from math import ceil, sqrt

import torch
from torch import nn
from torch.nn import functional as F


def sparsemax(scores):
    """Project each row to a probability simplex with exact zero entries."""
    centered = scores - scores.max(dim=1, keepdim=True).values
    sorted_scores = centered.sort(dim=1, descending=True).values
    ranks = torch.arange(
        1, centered.shape[1] + 1, device=scores.device, dtype=scores.dtype
    )
    cumulative = sorted_scores.cumsum(dim=1) - 1
    support = (ranks * sorted_scores > cumulative).sum(dim=1, keepdim=True)
    threshold = cumulative.gather(1, support - 1) / support
    return (centered - threshold).clamp_min(0)


class GhostBatchNorm(nn.Module):
    def __init__(self, features, virtual_size=64):
        super().__init__()
        self.norm = nn.BatchNorm1d(features, momentum=0.02)
        self.virtual_size = virtual_size

    def forward(self, values):
        if not self.training:
            return self.norm(values)
        chunks = ceil(len(values) / self.virtual_size)
        return torch.cat([self.norm(chunk) for chunk in values.chunk(chunks)], dim=0)


class GLULayer(nn.Module):
    def __init__(self, input_dim, width, shared_linear=None):
        super().__init__()
        self.linear = shared_linear or nn.Linear(input_dim, 2 * width, bias=False)
        self.norm = GhostBatchNorm(2 * width)

    def forward(self, values):
        return F.glu(self.norm(self.linear(values)), dim=1)


class FeatureTransformer(nn.Module):
    def __init__(self, input_dim, width, shared):
        super().__init__()
        self.first = GLULayer(input_dim, width, shared[0])
        self.rest = nn.ModuleList([
            GLULayer(width, width, shared[1]),
            GLULayer(width, width),
            GLULayer(width, width),
        ])

    def forward(self, features):
        values = self.first(features)
        for layer in self.rest:
            values = (values + layer(values)) / sqrt(2)
        return values


class TabNet(nn.Module):
    def __init__(self, input_dim, outputs, n_d=16, n_a=16, steps=3, gamma=1.3):
        super().__init__()
        self.n_d = n_d
        self.gamma = gamma
        self.input_norm = nn.BatchNorm1d(input_dim)
        width = n_d + n_a
        shared = (
            nn.Linear(input_dim, 2 * width, bias=False),
            nn.Linear(width, 2 * width, bias=False),
        )
        self.initial = FeatureTransformer(input_dim, width, shared)
        self.transformers = nn.ModuleList([
            FeatureTransformer(input_dim, width, shared) for _ in range(steps)
        ])
        self.attention = nn.ModuleList([
            nn.Sequential(nn.Linear(n_a, input_dim, bias=False), GhostBatchNorm(input_dim))
            for _ in range(steps)
        ])
        self.head = nn.Linear(n_d, outputs, bias=False)

    def forward(self, features):
        features = self.input_norm(features)
        attention_state = self.initial(features)[:, self.n_d:]
        prior = torch.ones_like(features)
        decision = features.new_zeros((len(features), self.n_d))
        entropy = features.new_zeros(())
        for attention, transform in zip(self.attention, self.transformers):
            mask = sparsemax(attention(attention_state) * prior)
            prior = prior * (self.gamma - mask)
            transformed = transform(mask * features)
            decision = decision + F.relu(transformed[:, :self.n_d])
            attention_state = transformed[:, self.n_d:]
            entropy = entropy - (mask * mask.clamp_min(1e-12).log()).sum(dim=1).mean()
        return self.head(decision), entropy / len(self.attention)
