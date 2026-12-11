"""Reusable classification metrics and single-sample CPU timing for Lab 3/4."""

from time import perf_counter_ns

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.common import CLASS_NAMES


def classification_metrics(y_true, probabilities, class_names=CLASS_NAMES):
    """Return summary metrics, class-level rows and the raw confusion matrix."""
    labels = np.arange(len(class_names))
    if probabilities.shape != (len(y_true), len(labels)):
        raise ValueError("One probability per row and per class is required.")
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1):
        raise ValueError("Expected finite softmax probabilities.")
    predicted = probabilities.argmax(axis=1)
    one_hot = np.eye(len(labels), dtype=np.int64)[y_true]
    overall = {"accuracy": accuracy_score(y_true, predicted)}
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, predicted, labels=labels, average=average, zero_division=0
        )
        overall[f"{average}_precision"] = precision
        overall[f"{average}_recall"] = recall
        overall[f"{average}_f1"] = f1
    overall["roc_auc_ovr"] = roc_auc_score(
        y_true, probabilities, labels=labels, multi_class="ovr", average="macro"
    )
    overall["pr_auc_ap"] = average_precision_score(one_hot, probabilities, average="macro")
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, predicted, labels=labels, zero_division=0
    )
    per_class = [
        {
            "class": name, "precision": prec[i], "recall": rec[i],
            "f1": f1[i], "support": support[i],
            "pr_auc_ap": average_precision_score(one_hot[:, i], probabilities[:, i]),
        }
        for i, name in enumerate(class_names)
    ]
    confusion = confusion_matrix(y_true, predicted, labels=labels)
    return overall, per_class, confusion


@torch.inference_mode()
def predict_probabilities(model, matrix, logits_only, batch_size=256):
    model.eval()
    batches = torch.from_numpy(matrix).split(batch_size)
    probabilities = [logits_only(model(batch)).softmax(dim=1) for batch in batches]
    return torch.cat(probabilities).cpu().numpy()


@torch.inference_mode()
def latency_ms(model, matrix, warmup=20, samples=300):
    """Time the model forward pass for one already-encoded row on one CPU thread."""
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model.eval()
        rows = list(torch.from_numpy(matrix[:samples]).split(1))
        if not rows:
            raise ValueError("Provide at least one sample for latency measurement.")
        warm_row = rows[0]
        for _ in range(warmup):
            model(warm_row)
        start = perf_counter_ns()
        for row in rows:
            model(row)
        return (perf_counter_ns() - start) / 1_000_000 / len(rows)
    finally:
        torch.set_num_threads(old_threads)
