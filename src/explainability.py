"""SHAP explanations for SG-FusionNet. Shared by inference and evaluation.

GradientSHAP (expected gradients; Lundberg & Lee, NeurIPS 2017; Erion et al.,
Nature Machine Intelligence 2021) explains each class probability relative
to a fixed background of encoded training rows. The model sees 129 encoded
columns, but a person thinks in the 36 raw UCI fields. SHAP values are
additive, so the values of all one-hot columns of one raw field are summed
to give that field's contribution. This module reads no dataset.
"""

import numpy as np
import torch
from torch import nn


class ProbabilityModel(nn.Module):
    """Wrap a logit model so SHAP explains softmax probabilities."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features):
        return self.model(features).softmax(dim=1)


def gradient_shap(model, inputs, background, nsamples=200, seed=0, batch_size=200):
    """Return SHAP values with shape [rows, encoded_columns, classes]."""
    import shap

    model.eval()
    wrapped = ProbabilityModel(model).eval()
    explainer = shap.GradientExplainer(
        wrapped, torch.from_numpy(np.ascontiguousarray(background, dtype=np.float32)),
        batch_size=batch_size,
    )
    values = explainer.shap_values(
        torch.from_numpy(np.ascontiguousarray(inputs, dtype=np.float32)),
        nsamples=nsamples, rseed=seed,
    )
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 3 or values.shape[:2] != inputs.shape:
        raise ValueError(f"Unexpected SHAP output shape {values.shape}.")
    return values


def owner_matrix(owners, raw_features):
    """0/1 matrix that sums encoded-column SHAP values into raw-feature values."""
    index = {name: position for position, name in enumerate(raw_features)}
    matrix = np.zeros((len(owners), len(raw_features)))
    for column, owner in enumerate(owners):
        matrix[column, index[owner]] = 1.0
    return matrix


def aggregate_to_raw(values, owners, raw_features):
    """[rows, encoded, classes] -> [rows, raw_features, classes]."""
    return np.einsum("nec,er->nrc", values, owner_matrix(owners, raw_features))


@torch.inference_mode()
def expected_probabilities(model, background):
    """Mean predicted probability over the background: the SHAP base value."""
    model.eval()
    return model(torch.from_numpy(background)).softmax(dim=1).mean(dim=0).numpy()
