"""SHAP explanations for SG-FusionNet. Shared by inference and evaluation.

GradientSHAP (expected gradients; Lundberg & Lee, NeurIPS 2017; Erion et al.,
Nature Machine Intelligence 2021) explains each class probability relative
to a fixed background of encoded training rows. `gradient_shap` samples the
path at random (used offline for the global Lab 4 figures); `expected_gradients`
uses a fixed grid so a single student's attributions add up exactly (used by
the web app). The model sees 129 encoded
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


def expected_gradients(model, inputs, background, steps=16, max_points=8192):
    """Expected Gradients on a fixed alpha grid. Returns [rows, encoded_columns, classes].

    Expected Gradients (Erion et al., 2021) is the estimator behind SHAP's GradientExplainer:
    phi = E[(x - x') * grad f(x' + a (x - x'))] over background rows x' and a ~ U(0, 1).
    GradientExplainer draws (x', a) pairs at random, so with 200 draws the attributions of one
    student can miss f(x) - E f(x') by 0.05-0.25. Here every background row is paired with the
    same `steps` midpoints of [0, 1]. Each row then contributes a Riemann sum of its path integral,
    and the attributions add up: base value + sum(phi) = f(x) up to a small quadrature residual,
    which the caller reports. f is the softmax probability of each class.
    """
    model.eval()
    wrapped = ProbabilityModel(model).eval()
    base = torch.from_numpy(np.ascontiguousarray(background, dtype=np.float32))
    rows, dim = base.shape
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    per_chunk = max(1, max_points // rows)
    results = []
    for features in np.ascontiguousarray(inputs, dtype=np.float32):
        target = torch.from_numpy(features)
        diff = target - base                                              # [rows, dim]
        gradient_sum = None
        for start in range(0, steps, per_chunk):
            chunk = alphas[start:start + per_chunk]
            points = (base[None] + chunk[:, None, None] * diff[None]).reshape(-1, dim).requires_grad_(True)
            with torch.enable_grad():
                probabilities = wrapped(points)
                classes = probabilities.shape[1]
                grads = []
                for c in range(classes):
                    grad, = torch.autograd.grad(probabilities[:, c].sum(), points, retain_graph=c < classes - 1)
                    grads.append(grad.reshape(len(chunk), rows, dim).sum(dim=0))
            part = torch.stack(grads, dim=-1)                                 # [rows, dim, classes]
            gradient_sum = part if gradient_sum is None else gradient_sum + part
        values = (diff[..., None] * gradient_sum / steps).mean(dim=0)          # [dim, classes]
        results.append(values.detach().numpy().astype(np.float64))
    return np.stack(results)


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
