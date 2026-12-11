"""Four neural baselines that share the same training and evaluation code."""

import torch
from torch import nn

from src.baselines.tabnet import TabNet
from src.common import CLASS_NAMES


class MLP(nn.Sequential):
    def __init__(self, input_dim, outputs):
        layers = []
        for width in (256, 128, 64):
            layers.extend([
                nn.Linear(input_dim, width), nn.BatchNorm1d(width),
                nn.ReLU(), nn.Dropout(0.30),
            ])
            input_dim = width
        super().__init__(*layers, nn.Linear(input_dim, outputs))


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.Linear(width, 2 * width),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(2 * width, width),
            nn.Dropout(0.10),
        )

    def forward(self, features):
        return features + self.block(features)


class ResidualMLP(nn.Sequential):
    def __init__(self, input_dim, outputs):
        width = 128
        super().__init__(
            nn.Linear(input_dim, width),
            *(ResidualBlock(width) for _ in range(3)),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Linear(width, outputs),
        )


class CNN1D(nn.Module):
    def __init__(self, input_dim, outputs):
        super().__init__()
        channels = 1
        layers = []
        for width in (32, 64, 128):
            layers.extend([
                nn.Conv1d(channels, width, kernel_size=3, padding=1),
                nn.BatchNorm1d(width),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ])
            channels = width
        self.filters = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(2 * channels, 64), nn.ReLU(),
            nn.Dropout(0.25), nn.Linear(64, outputs),
        )

    def forward(self, features):
        encoded = self.filters(features.unsqueeze(1))
        pooled = torch.cat([encoded.mean(dim=2), encoded.amax(dim=2)], dim=1)
        return self.head(pooled)


BASELINES = {
    "mlp": ("MLP", "baseline_1_mlp_best.pt", MLP),
    "resmlp": ("Residual MLP", "baseline_2_resmlp_best.pt", ResidualMLP),
    "cnn1d": ("1D-CNN", "baseline_3_cnn1d_best.pt", CNN1D),
    "tabnet": ("TabNet", "baseline_4_tabnet_best.pt", TabNet),
}


def build_model(key, input_dim):
    return BASELINES[key][2](input_dim, len(CLASS_NAMES))


def logits_only(output):
    return output[0] if isinstance(output, tuple) else output


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
