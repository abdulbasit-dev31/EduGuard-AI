"""Module 6: unified comparison of the four Lab 3 baselines and SG-FusionNet.

Run from the project root:  python -m src.evaluate_lab4

All five models are reloaded from saved weights and scored by the unchanged
src/metrics.py on the locked Lab 3 test split (664 students). Latency for all
five is re-measured here with the same function, interleaved over repeats, so
every number in the master table comes from one machine and one protocol.

Outputs (experiments/):
  lab4_master_comparison.csv      template table plus extra columns
  lab4_per_class_metrics.csv      precision, recall, F1 and AP per class
  lab4_confusion_matrices.json
  lab4_bootstrap.json             paired bootstrap of Macro-F1 differences
  lab4_failure_cases.csv          five audited test errors of SG-FusionNet
  lab4_shap_global.csv            mean |SHAP| per raw field and class (test set)
  lab4_inference_check.json       raw-input ModelPredictor vs evaluation path
  figures/lab4_*.png              figures used in the Lab 4 report
and samples/unseen_student.json, samples/unseen_students.csv for inference demos.
"""

import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_recall_curve, roc_curve
from sklearn.neighbors import NearestNeighbors

from src.baselines.checkpoints import load_manifest, reload_checkpoint
from src.baselines.models import BASELINES, logits_only
from src.common import CLASS_NAMES, CONFIG, PATHS, ROOT, read_json, sha256, write_json
from src.data_pipeline import SPLIT_FILE, load_raw, load_splits
from src.explainability import aggregate_to_raw, gradient_shap
from src.inference import ModelPredictor, save_explanation_plot
from src.metrics import classification_metrics, latency_ms, predict_probabilities
from src.proposed_model import (
    GROUP_SHORT_NAMES, attention_rollout, count_parameters, encoded_feature_owners,
    load_proposed_checkpoint,
)
from src.train_proposed import BACKGROUND_FILE, BEST_MODEL


EXPERIMENTS = PATHS["experiments"]
FIGURES = EXPERIMENTS / "figures"
PROPOSED = "SG-FusionNet (ours)"
COLORS = {"MLP": "#0F766E", "Residual MLP": "#315EA8", "1D-CNN": "#C36926",
          "TabNet": "#88558D", PROPOSED: "#C0262D"}
CLASS_COLORS = ("#B4443C", "#D69E2E", "#2F6DB5")
LATENCY_REPEATS = 5
BOOTSTRAP_ROUNDS = 2000
AUDIT_FIELDS = (
    "Curricular units 1st sem (enrolled)", "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)", "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
    "Tuition fees up to date", "Debtor", "Scholarship holder", "Age at enrollment",
)


def references():
    papers = {paper["tag"]: paper for paper in read_json(ROOT / "docs" / "literature.json")}

    def cite(*tags):
        return "; ".join(
            f"{papers[t]['name']}, {papers[t]['journal']} {papers[t]['year']} [{t}]" for t in tags
        )

    return {
        "mlp": ("Baseline 1", cite("1", "7")),
        "resmlp": ("Baseline 2", cite("4")),
        "cnn1d": ("Baseline 3", cite("3")),
        "tabnet": ("Baseline 4", cite("5", "6")),
    }


def fast_macro_f1(y_true, y_pred, classes=3):
    matrix = np.bincount(classes * y_true + y_pred, minlength=classes * classes).reshape(classes, classes)
    tp = np.diag(matrix).astype(float)
    precision = np.divide(tp, matrix.sum(0), out=np.zeros(classes), where=matrix.sum(0) > 0)
    recall = np.divide(tp, matrix.sum(1), out=np.zeros(classes), where=matrix.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(classes), where=precision + recall > 0)
    return f1.mean()


def paired_bootstrap(y, predictions, reference, rounds=BOOTSTRAP_ROUNDS, seed=CONFIG["seed"]):
    """Resample test students with replacement; same resample for both models."""
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(y), size=(rounds, len(y)))
    result = {}
    ours = np.array([fast_macro_f1(y[s], predictions[reference][s]) for s in samples])
    result[reference] = {
        "macro_f1_ci95": np.percentile(ours, [2.5, 97.5]).tolist(),
    }
    for name, predicted in predictions.items():
        if name == reference:
            continue
        theirs = np.array([fast_macro_f1(y[s], predicted[s]) for s in samples])
        delta = ours - theirs
        result[name] = {
            "macro_f1_ci95": np.percentile(theirs, [2.5, 97.5]).tolist(),
            "delta_mean": float(delta.mean()),
            "delta_ci95": np.percentile(delta, [2.5, 97.5]).tolist(),
            "p_proposed_better": float((delta > 0).mean()),
        }
    return {"rounds": rounds, "seed": seed, "reference": reference, "comparisons": result}


def confusion_figure(matrices, path):
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.4), layout="constrained")
    for axis, (label, matrix) in zip(axes.flat, matrices.items()):
        fractions = matrix / matrix.sum(axis=1, keepdims=True)
        axis.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(matrix.shape):
            axis.text(j, i, str(matrix[i, j]), va="center", ha="center", fontsize=10,
                      color="white" if fractions[i, j] > 0.55 else "#132b44")
        axis.set(title=label, xticks=range(3), yticks=range(3),
                 xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        axis.set_xlabel("Predicted", fontsize=8)
        axis.set_ylabel("Actual", fontsize=8)
        axis.tick_params(labelsize=8)
    best_baseline = max((k for k in matrices if k != PROPOSED),
                        key=lambda k: fast_macro_f1_from_matrix(matrices[k]))
    difference = matrices[PROPOSED] - matrices[best_baseline]
    axis = axes.flat[5]
    limit = max(1, np.abs(difference).max())
    axis.imshow(difference, cmap="RdBu", vmin=-limit, vmax=limit)
    for i, j in np.ndindex(difference.shape):
        axis.text(j, i, f"{difference[i, j]:+d}", va="center", ha="center", fontsize=10)
    axis.set(title=f"Ours − {best_baseline} (counts)", xticks=range(3), yticks=range(3),
             xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    axis.set_xlabel("Predicted", fontsize=8)
    axis.set_ylabel("Actual", fontsize=8)
    axis.tick_params(labelsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return best_baseline


def fast_macro_f1_from_matrix(matrix):
    tp = np.diag(matrix).astype(float)
    precision = tp / np.maximum(matrix.sum(0), 1)
    recall = tp / np.maximum(matrix.sum(1), 1)
    return np.mean(np.divide(2 * precision * recall, precision + recall,
                             out=np.zeros(len(tp)), where=precision + recall > 0))


def curves_figure(y, probabilities, path):
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), layout="constrained")
    for column, name in enumerate(CLASS_NAMES):
        positive = y == column
        roc_axis, pr_axis = axes[0, column], axes[1, column]
        for label, scores in probabilities.items():
            width = 2.2 if label == PROPOSED else 1.2
            fpr, tpr, _ = roc_curve(positive, scores[:, column])
            precision, recall, _ = precision_recall_curve(positive, scores[:, column])
            roc_axis.plot(fpr, tpr, color=COLORS[label], lw=width, label=label)
            pr_axis.plot(recall, precision, color=COLORS[label], lw=width, label=label)
        roc_axis.plot([0, 1], [0, 1], "--", color="#687483", lw=0.8)
        pr_axis.axhline(positive.mean(), color="#687483", lw=0.8, ls="--")
        roc_axis.set(title=f"{name} | ROC", xlabel="False positive rate", ylabel="True positive rate")
        pr_axis.set(title=f"{name} | Precision-recall", xlabel="Recall", ylabel="Precision")
        for axis in (roc_axis, pr_axis):
            axis.set(xlim=(0, 1), ylim=(0, 1.02))
            axis.grid(alpha=0.18)
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def learning_curve_figure(path):
    history = pd.read_csv(EXPERIMENTS / "logs" / "proposed.csv")
    best = int(history.loc[history["val_macro_f1"].idxmax(), "epoch"])
    fig, (loss_axis, f1_axis) = plt.subplots(1, 2, figsize=(9.6, 2.9), layout="constrained")
    loss_axis.plot(history["epoch"], history["train_ce"], color="#0F766E", lw=2, label="Train CE")
    loss_axis.plot(history["epoch"], history["val_ce"], color="#315EA8", lw=2, label="Validation CE")
    loss_axis.plot(history["epoch"], history["train_loss"], color="#C36926", lw=1.4, ls=":",
                   label="Training objective (CB-Focal + teachers)")
    f1_axis.plot(history["epoch"], history["val_macro_f1"], color="#C0262D", lw=2,
                 label="Validation Macro-F1")
    for axis in (loss_axis, f1_axis):
        axis.axvline(best, color="#67727f", ls="--", lw=1, label="Saved epoch")
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.18)
        axis.legend(frameon=False, fontsize=7.5)
    loss_axis.set(title="SG-FusionNet loss curves", ylabel="Loss")
    f1_axis.set(title="Model selection signal", ylabel="Macro-F1")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def shap_figure(raw_shap, raw_frame, raw_features, numeric_features, path, top=12):
    importance = np.abs(raw_shap).mean(axis=0)                          # [features, classes]
    order = np.argsort(-importance.sum(axis=1))[:top][::-1]
    fig, (bar_axis, swarm_axis) = plt.subplots(
        1, 2, figsize=(11.6, 4.3), width_ratios=(1, 1.05), layout="constrained"
    )
    left = np.zeros(len(order))
    for c, name in enumerate(CLASS_NAMES):
        bar_axis.barh(range(len(order)), importance[order, c], left=left,
                      color=CLASS_COLORS[c], label=name)
        left += importance[order, c]
    bar_axis.set_yticks(range(len(order)), [raw_features[i] for i in order], fontsize=7.5)
    bar_axis.set_xlabel("Mean |SHAP| on class probability (664 test students)")
    bar_axis.set_title("Global importance (one-hot columns summed per raw field)", fontsize=9.5)
    bar_axis.legend(frameon=False, fontsize=8, loc="lower right")
    bar_axis.grid(axis="x", alpha=0.2)

    dropout = raw_shap[:, :, 0]
    numeric = [i for i, name in enumerate(raw_features) if name in numeric_features]
    numeric_order = sorted(numeric, key=lambda i: -np.abs(dropout[:, i]).mean())[:10][::-1]
    rng = np.random.default_rng(0)
    for row, feature in enumerate(numeric_order):
        values = raw_frame.iloc[:, feature].to_numpy(dtype=float)
        ranks = pd.Series(values).rank(pct=True).to_numpy()
        jitter = rng.uniform(-0.28, 0.28, size=len(values))
        points = swarm_axis.scatter(dropout[:, feature], row + jitter, c=ranks, cmap="coolwarm",
                                    s=6, alpha=0.75, linewidths=0)
    swarm_axis.axvline(0, color="#4B5563", lw=0.8)
    swarm_axis.set_yticks(range(len(numeric_order)), [raw_features[i] for i in numeric_order], fontsize=7.5)
    swarm_axis.set_xlabel("SHAP contribution to P(Dropout)")
    swarm_axis.set_title("Dropout drivers (numeric fields; colour = value percentile)", fontsize=9.5)
    swarm_axis.grid(axis="x", alpha=0.2)
    colorbar = fig.colorbar(points, ax=swarm_axis, pad=0.01, fraction=0.04)
    colorbar.set_label("Low → high value", fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return importance


def attention_figure(relevance, y, group_names, path):
    labels = [GROUP_SHORT_NAMES[name] for name in group_names]
    means = np.stack([relevance[y == c].mean(axis=0) for c in range(len(CLASS_NAMES))])
    fig, axis = plt.subplots(figsize=(7.4, 2.25), layout="constrained")
    image = axis.imshow(means, cmap="Greens", aspect="auto")
    for i, j in np.ndindex(means.shape):
        axis.text(j, i, f"{means[i, j]:.2f}", ha="center", va="center", fontsize=8,
                  color="white" if (means[i, j] - means.min()) > 0.6 * (means.max() - means.min()) else "#132b44")
    axis.set_xticks(range(len(labels)), labels, fontsize=8)
    axis.set_yticks(range(len(CLASS_NAMES)), [f"Actual {name}" for name in CLASS_NAMES], fontsize=8)
    axis.set_title("Mean CLS attention-rollout relevance of each semantic group (test set)", fontsize=9.5)
    fig.colorbar(image, ax=axis, fraction=0.03, pad=0.01)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return means


def failure_audit(y, probabilities, raw_frame, rows, raw_shap, train_x, train_y, test_x,
                  baseline_predictions, raw_features):
    predicted = probabilities.argmax(axis=1)
    wrong = np.flatnonzero(predicted != y)
    candidates = []
    for actual in range(3):
        for guess in range(3):
            cell = wrong[(y[wrong] == actual) & (predicted[wrong] == guess)]
            if len(cell):
                best = cell[np.argmax(probabilities[cell, guess])]
                candidates.append((probabilities[best, guess], best, len(cell)))
    chosen = [index for _, index, _ in sorted(candidates, reverse=True)[:5]]
    neighbours = NearestNeighbors(n_neighbors=10).fit(train_x)
    _, nearest = neighbours.kneighbors(test_x[chosen])
    cases = []
    for position, index in enumerate(chosen):
        guess = int(predicted[index])
        contributions = raw_shap[index, :, guess]
        drivers = np.argsort(-contributions)[:3]
        counter = np.argsort(contributions)[:2]
        neighbour_labels = np.bincount(train_y[nearest[position]], minlength=3)
        record = {
            "case": position + 1,
            "source_row": int(rows[index]),
            "actual": CLASS_NAMES[y[index]],
            "predicted": CLASS_NAMES[guess],
            "confidence": float(probabilities[index, guess]),
            "p_actual": float(probabilities[index, y[index]]),
            "baselines_wrong": int(sum(pred[index] != y[index] for pred in baseline_predictions.values())),
            "baseline_predictions": "; ".join(
                f"{name}={CLASS_NAMES[pred[index]]}" for name, pred in baseline_predictions.items()),
            "train_neighbours_D_E_G": "/".join(str(int(v)) for v in neighbour_labels),
            "top_shap_for_prediction": "; ".join(
                f"{raw_features[i]} ({contributions[i]:+.3f})" for i in drivers),
            "top_shap_against_prediction": "; ".join(
                f"{raw_features[i]} ({contributions[i]:+.3f})" for i in counter),
        }
        for field in AUDIT_FIELDS:
            record[field] = float(raw_frame.iloc[index][field])
        cases.append(record)
    return pd.DataFrame(cases)


def write_samples(raw_features_frame, y, rows):
    """Held-out test students in raw UCI form for the inference demo."""
    samples = PATHS["samples"]
    samples.mkdir(parents=True, exist_ok=True)
    chosen = [int(np.flatnonzero(y == code)[0]) for code in range(3)]
    first = raw_features_frame.iloc[chosen[0]]
    record = {name: (int(v) if float(v).is_integer() else float(v)) for name, v in first.items()}
    (samples / "unseen_student.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    demo = raw_features_frame.iloc[chosen].copy()
    demo.insert(0, "Source row", [int(rows[i]) for i in chosen])
    demo["Target"] = [CLASS_NAMES[y[i]] for i in chosen]
    demo.drop(columns="Source row").to_csv(samples / "unseen_students.csv", sep=";", index=False)
    return {"unseen_student.json": int(rows[chosen[0]]),
            "unseen_students.csv": [int(rows[i]) for i in chosen],
            "labels": [CLASS_NAMES[y[i]] for i in chosen]}


def evaluate():
    FIGURES.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    record = read_json(PATHS["manifest"])["proposed"]
    if sha256(BEST_MODEL) != record["sha256"]:
        raise ValueError("best_model.pt does not match the manifest.")
    splits = load_splits(("train", "test"))
    train_x, train_y = splits["train"]
    test_x, test_y = splits["test"]
    lab3 = pd.read_csv(EXPERIMENTS / "lab3_baselines_table.csv").set_index("model")
    refs = references()
    torch.set_num_threads(1)

    models, meta = {}, {}
    for key, (label, _, _) in BASELINES.items():
        models[label] = reload_checkpoint(key, manifest)
        meta[label] = {"category": refs[key][0], "reference": refs[key][1],
                       "params": manifest["models"][key]["params"],
                       "lab3_macro_f1": float(lab3.loc[label, "macro_f1"])}
    proposed, checkpoint = load_proposed_checkpoint(BEST_MODEL)
    models[PROPOSED] = proposed
    meta[PROPOSED] = {"category": "Proposed (Ours)",
                      "reference": "EduGuard SG-FusionNet: semantic-group MHSA + gated residual fusion + CB-Focal + self-distillation",
                      "params": count_parameters(proposed), "lab3_macro_f1": np.nan}

    timings = {label: [] for label in models}
    for _ in range(LATENCY_REPEATS):
        for label, model in models.items():
            timings[label].append(latency_ms(model, test_x, **CONFIG["benchmark"]))

    rows, class_rows, matrices, probabilities, predictions = [], [], {}, {}, {}
    for label, model in models.items():
        scores = predict_probabilities(model, test_x, logits_only)
        summary, per_class, matrix = classification_metrics(test_y, scores)
        train_scores = predict_probabilities(model, train_x, logits_only)
        train_f1 = f1_score(train_y, train_scores.argmax(1), average="macro", zero_division=0)
        per = {entry["class"]: entry for entry in per_class}
        rows.append({
            "category": meta[label]["category"], "model": label, "reference": meta[label]["reference"],
            "params_m": meta[label]["params"] / 1_000_000,
            "accuracy": summary["accuracy"], "macro_precision": summary["macro_precision"],
            "macro_recall": summary["macro_recall"], "macro_f1": summary["macro_f1"],
            "roc_auc_ovr": summary["roc_auc_ovr"], "pr_auc_ap": summary["pr_auc_ap"],
            "latency_ms": float(np.median(timings[label])),
            "latency_ms_min": float(np.min(timings[label])),
            "latency_ms_max": float(np.max(timings[label])),
            "weighted_f1": summary["weighted_f1"],
            "dropout_recall": per["Dropout"]["recall"], "dropout_f1": per["Dropout"]["f1"],
            "enrolled_recall": per["Enrolled"]["recall"], "enrolled_f1": per["Enrolled"]["f1"],
            "graduate_f1": per["Graduate"]["f1"],
            "train_macro_f1": train_f1, "train_test_macro_f1_gap": train_f1 - summary["macro_f1"],
            "lab3_reported_macro_f1": meta[label]["lab3_macro_f1"],
        })
        for entry in per_class:
            class_rows.append({"model": label, **entry})
        matrices[label] = matrix
        probabilities[label] = scores
        predictions[label] = scores.argmax(axis=1)

    table = pd.DataFrame(rows)
    baselines = table[table["model"] != PROPOSED]
    reproduced = np.allclose(baselines["macro_f1"], baselines["lab3_reported_macro_f1"], atol=0.002)
    if not reproduced:
        raise ValueError("Baseline test Macro-F1 differs from the Lab 3 benchmark CSV.")
    table.to_csv(EXPERIMENTS / "lab4_master_comparison.csv", index=False)
    pd.DataFrame(class_rows).to_csv(EXPERIMENTS / "lab4_per_class_metrics.csv", index=False)
    write_json(EXPERIMENTS / "lab4_confusion_matrices.json",
               {label: matrix.tolist() for label, matrix in matrices.items()})
    bootstrap = paired_bootstrap(test_y, predictions, PROPOSED)
    write_json(EXPERIMENTS / "lab4_bootstrap.json", bootstrap)

    best_baseline = confusion_figure(matrices, FIGURES / "lab4_confusion_matrices.png")
    curves_figure(test_y, probabilities, FIGURES / "lab4_roc_pr_curves.png")
    learning_curve_figure(FIGURES / "lab4_learning_curve.png")

    # Explainability on the whole test set.
    schema = read_json(PATHS["preprocessors"] / "feature_schema.json")
    owners = encoded_feature_owners(schema)
    background = np.load(BACKGROUND_FILE)
    shap_values = gradient_shap(proposed, test_x, background,
                                nsamples=CONFIG["proposed"]["shap_samples"], seed=0)
    raw_shap = aggregate_to_raw(shap_values, owners, schema["raw_features"])
    features, labels = load_raw()
    test_rows = read_json(SPLIT_FILE)["rows"]["test"]
    raw_test = features.iloc[test_rows].reset_index(drop=True)
    if not np.array_equal(labels[test_rows], test_y):
        raise ValueError("Raw and encoded test rows are not aligned.")
    importance = shap_figure(raw_shap, raw_test, schema["raw_features"], schema["numeric_features"],
                             FIGURES / "lab4_shap_global.png")
    shap_table = pd.DataFrame(importance, columns=[f"mean_abs_shap_{c}" for c in CLASS_NAMES])
    shap_table.insert(0, "feature", schema["raw_features"])
    shap_table["mean_abs_shap_total"] = importance.sum(axis=1)
    shap_table.sort_values("mean_abs_shap_total", ascending=False).to_csv(
        EXPERIMENTS / "lab4_shap_global.csv", index=False)
    with torch.inference_mode():
        _, details = proposed(torch.from_numpy(test_x), return_details=True)
    relevance = attention_rollout(details["attention"]).numpy()
    group_means = attention_figure(relevance, test_y, checkpoint["config"]["group_names"],
                                   FIGURES / "lab4_attention_groups.png")

    baseline_predictions = {label: predictions[label] for label in predictions if label != PROPOSED}
    cases = failure_audit(test_y, probabilities[PROPOSED], raw_test, test_rows, raw_shap,
                          train_x, train_y, test_x, baseline_predictions, schema["raw_features"])
    cases.to_csv(EXPERIMENTS / "lab4_failure_cases.csv", index=False)

    # Samples, then the decoupled predictor on raw records.
    sample_rows = write_samples(raw_test, test_y, test_rows)
    predictor = ModelPredictor()
    raw_probabilities = predictor.predict_proba(raw_test)
    difference = float(np.abs(raw_probabilities - probabilities[PROPOSED]).max())
    example = predictor.predict(PATHS["samples"] / "unseen_student.json", top_k=10)
    save_explanation_plot(example, FIGURES / "lab4_inference_example.png")
    for detail in ("all_contributions", "per_class", "attention_maps", "gate_values", "groups"):
        example["explanation"].pop(detail, None)
    write_json(EXPERIMENTS / "lab4_inference_check.json", {
        "max_abs_probability_difference_raw_vs_encoded": difference,
        "consistent": difference < 1e-5,
        "samples": sample_rows,
        "example_prediction": example,
    })
    if difference >= 1e-5:
        raise ValueError("ModelPredictor disagrees with the evaluation pipeline.")

    print(table[["model", "params_m", "accuracy", "macro_precision", "macro_recall", "macro_f1",
                 "roc_auc_ovr", "pr_auc_ap", "latency_ms", "enrolled_f1"]].round(4).to_string(index=False))
    print(f"Best baseline by Macro-F1: {best_baseline}")
    for name, entry in bootstrap["comparisons"].items():
        if name != PROPOSED:
            print(f"  ours - {name}: {entry['delta_mean']:+.4f} "
                  f"(95% CI {entry['delta_ci95'][0]:+.4f}, {entry['delta_ci95'][1]:+.4f}) "
                  f"P(ours better) {entry['p_proposed_better']:.3f}")
    print(f"Attention by class:\n{np.round(group_means, 3)}")
    print(cases[["case", "source_row", "actual", "predicted", "confidence", "baselines_wrong",
                 "train_neighbours_D_E_G"]].to_string(index=False))
    print(f"Raw-input predictor matches the evaluation path (max diff {difference:.2e}).")
    return table


if __name__ == "__main__":
    evaluate()
