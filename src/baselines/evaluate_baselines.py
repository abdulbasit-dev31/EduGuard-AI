"""Benchmark saved weights and create figures for the Lab 3 report."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_recall_curve, roc_curve

from src.baselines.checkpoints import load_manifest, reload_checkpoint
from src.baselines.models import BASELINES, logits_only
from src.common import CLASS_MAP, CLASS_NAMES, CONFIG, PATHS, write_json
from src.data_pipeline import load_splits
from src.metrics import classification_metrics, latency_ms, predict_probabilities


COLORS = ("#0F766E", "#315EA8", "#C36926", "#88558D")


def learning_curves(figures, manifest):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.2), layout="constrained")
    for axis, (key, (label, _, _)) in zip(axes.flat, BASELINES.items()):
        history = pd.read_csv(PATHS["experiments"] / "logs" / f"{key}.csv")
        best = manifest["models"][key]["best_val_epoch"]
        axis.plot(history["epoch"], history["train_ce"], label="Train", color=COLORS[0], lw=2)
        axis.plot(history["epoch"], history["val_ce"], label="Validation", color=COLORS[1], lw=2)
        axis.axvline(best, color="#67727f", ls="--", lw=1, label="Saved epoch")
        axis.set(title=label, xlabel="Epoch", ylabel="Cross-entropy")
        axis.grid(alpha=0.18)
        axis.legend(frameon=False, ncol=3, fontsize=8)
    fig.savefig(figures / "learning_curves.png", dpi=170)
    plt.close(fig)


def confusion_matrices(figures, matrices):
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 6.1), layout="constrained")
    for axis, (label, matrix) in zip(axes.flat, matrices.items()):
        fractions = matrix / matrix.sum(axis=1, keepdims=True)
        axis.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(matrix.shape):
            axis.text(j, i, str(matrix[i, j]), va="center", ha="center",
                      color="white" if fractions[i, j] > 0.55 else "#132b44")
        axis.set(title=label, xticks=range(3), yticks=range(3),
                 xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                 xlabel="Predicted", ylabel="Actual")
    fig.savefig(figures / "confusion_matrices.png", dpi=170)
    plt.close(fig)


def outcome_curves(figures, y, probabilities):
    enrolled = y == CLASS_MAP["Enrolled"]
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    for color, (name, scores) in zip(COLORS, probabilities.items()):
        fpr, tpr, _ = roc_curve(enrolled, scores[:, CLASS_MAP["Enrolled"]])
        precision, recall, _ = precision_recall_curve(enrolled, scores[:, CLASS_MAP["Enrolled"]])
        roc.plot(fpr, tpr, label=name, color=color, lw=1.7)
        pr.plot(recall, precision, label=name, color=color, lw=1.7)
    roc.plot([0, 1], [0, 1], "--", color="#687483", lw=1)
    pr.axhline(enrolled.mean(), color="#687483", lw=1, ls="--", label="Class share")
    roc.set(title="Enrolled | ROC", xlabel="False positive rate", ylabel="True positive rate")
    pr.set(title="Enrolled | Precision-recall", xlabel="Recall", ylabel="Precision")
    for axis in (roc, pr):
        axis.set(xlim=(0, 1), ylim=(0, 1.02))
        axis.legend(frameon=False, fontsize=8)
        axis.grid(alpha=0.18)
    fig.savefig(figures / "enrolled_roc_pr.png", dpi=170)
    plt.close(fig)


def evaluate():
    paths = PATHS["experiments"]
    figures = paths / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    splits = load_splits(("train", "test"))
    train_x, train_y = splits["train"]
    test_x, test_y = splits["test"]
    torch.set_num_threads(1)
    records, class_rows = [], []
    matrices, all_probs = {}, {}
    for key, (label, _, _) in BASELINES.items():
        model = reload_checkpoint(key, manifest)
        scores = predict_probabilities(model, test_x, logits_only)
        all_probs[label] = scores
        summary, per_class, matrix = classification_metrics(test_y, scores)
        params = manifest["models"][key]["params"]
        train_probs = predict_probabilities(model, train_x, logits_only)
        train_f1 = f1_score(train_y, train_probs.argmax(1), average="macro", zero_division=0)
        records.append({
            "model": label, "params_m": params / 1_000_000, **summary,
            "latency_ms": latency_ms(model, test_x, **CONFIG["benchmark"]),
            "best_val_macro_f1": manifest["models"][key]["best_val_macro_f1"],
            "train_macro_f1_at_best": train_f1,
            "train_test_macro_f1_gap": train_f1 - summary["macro_f1"],
        })
        for entry in per_class:
            class_rows.append({"model": label, **entry})
        matrices[label] = matrix

    table = pd.DataFrame(records)
    table.to_csv(paths / "lab3_baselines_table.csv", index=False)
    pd.DataFrame(class_rows).to_csv(paths / "lab3_per_class_metrics.csv", index=False)
    write_json(paths / "confusion_matrices.json", {key: mat.tolist() for key, mat in matrices.items()})
    learning_curves(figures, manifest)
    confusion_matrices(figures, matrices)
    outcome_curves(figures, test_y, all_probs)
    print(table[["model", "accuracy", "macro_f1", "roc_auc_ovr", "latency_ms"]].round(4).to_string(index=False))
    return table


if __name__ == "__main__":
    evaluate()
