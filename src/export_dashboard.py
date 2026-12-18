"""Export the research dashboard data for the web app (Lab Terminal, Mandatory Feature 4).

Offline evaluation script. It reloads the five stored models, scores the locked
664-student TEST split once and writes:

    experiments/dashboard/benchmarks.json   tables, curves, ablation, calibration, histories
    samples/demo_students.json               curated held-out students for the live demo

The web app only reads these JSON files; app/ never opens data/ or imports
training code. Every number is recomputed here and checked against the
Lab 4 CSVs (Macro-F1 must match to 1e-9).

    python -m src.export_dashboard
"""

import json
import platform

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import precision_recall_curve, roc_curve

from src.baselines.checkpoints import load_manifest, reload_checkpoint
from src.baselines.models import BASELINES, logits_only
from src.common import CLASS_NAMES, CONFIG, PATHS, ROOT, read_json, write_json
from src.data_pipeline import SPLIT_FILE, load_raw, load_splits
from src.inference import LOW_CONFIDENCE_THRESHOLD, MODEL_INFO, MODEL_ORDER, PROPOSED_KEY
from src.metrics import classification_metrics, predict_probabilities
from src.proposed_model import GROUP_SHORT_NAMES, SEMANTIC_GROUPS, VARIANTS, attention_rollout, load_proposed_checkpoint


EXPERIMENTS = PATHS["experiments"]
OUTPUT = EXPERIMENTS / "dashboard" / "benchmarks.json"
DEMO_FILE = PATHS["samples"] / "demo_students.json"
CSV_NAME = {"mlp": "MLP", "resmlp": "Residual MLP", "cnn1d": "1D-CNN", "tabnet": "TabNet",
            PROPOSED_KEY: "SG-FusionNet (ours)"}
LOG_FILE = {"mlp": "mlp", "resmlp": "resmlp", "cnn1d": "cnn1d", "tabnet": "tabnet", PROPOSED_KEY: "proposed"}


def r(value, digits=4):
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return [r(v, digits) for v in value]
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, digits)


def frame_records(frame, digits=4):
    out = []
    for record in frame.to_dict("records"):
        out.append({k: (r(v, digits) if isinstance(v, (float, np.floating)) else
                        int(v) if isinstance(v, (np.integer,)) else v) for k, v in record.items()})
    return out


def thin(xs, ys, thresholds, step=0.004):
    """Keep the points of a curve where x or y moves by at least `step` (shape preserved)."""
    keep = [0]
    for i in range(1, len(xs) - 1):
        j = keep[-1]
        if abs(xs[i] - xs[j]) >= step or abs(ys[i] - ys[j]) >= step:
            keep.append(i)
    keep.append(len(xs) - 1)
    return [r(xs[i]) for i in keep], [r(ys[i]) for i in keep], [r(thresholds[min(i, len(thresholds) - 1)])
                                                                  for i in keep]


def curves(y, probabilities):
    out = {"roc": {}, "pr": {}}
    for c, name in enumerate(CLASS_NAMES):
        truth = (y == c).astype(int)
        fpr, tpr, thr = roc_curve(truth, probabilities[:, c])
        thr = np.where(np.isfinite(thr), thr, 1.0)
        fx, ty, tt = thin(fpr, tpr, thr)
        out["roc"][name] = {"fpr": fx, "tpr": ty, "threshold": tt,
                            "auc": r(np.trapezoid(tpr, fpr))}
        precision, recall, thr = precision_recall_curve(truth, probabilities[:, c])
        thr = np.append(thr, 1.0)
        order = np.argsort(recall, kind="stable")
        rx, py, pt = thin(recall[order], precision[order], thr[order])
        ap = float(np.sum(np.diff(recall[::-1]) * precision[::-1][1:]))
        out["pr"][name] = {"recall": rx, "precision": py, "threshold": pt, "ap": r(ap),
                           "prevalence": r(truth.mean())}
    return out


def calibration(y, probabilities, bins=10):
    confidence, predicted = probabilities.max(axis=1), probabilities.argmax(axis=1)
    correct = predicted == y
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (confidence > low) & (confidence <= high)
        if inside.any():
            acc, conf = correct[inside].mean(), confidence[inside].mean()
            ece += inside.mean() * abs(acc - conf)
            rows.append({"low": r(low, 2), "high": r(high, 2), "count": int(inside.sum()),
                         "accuracy": r(acc), "confidence": r(conf)})
    return {"bins": rows, "ece": r(ece)}


def selective(y, probabilities):
    confidence, correct = probabilities.max(axis=1), probabilities.argmax(axis=1) == y
    points = []
    for t in np.round(np.arange(0.34, 0.991, 0.01), 2):
        kept = confidence >= t
        points.append({"threshold": float(t), "coverage": r(kept.mean()),
                       "accuracy": r(correct[kept].mean()) if kept.any() else None,
                       "flagged_accuracy": r(correct[~kept].mean()) if (~kept).any() else None})
    flagged = confidence < LOW_CONFIDENCE_THRESHOLD
    return {"curve": points, "at_threshold": {
        "threshold": LOW_CONFIDENCE_THRESHOLD, "flagged_share": r(flagged.mean()),
        "accuracy_flagged": r(correct[flagged].mean()) if flagged.any() else None,
        "accuracy_confident": r(correct[~flagged].mean()) if (~flagged).any() else None}}


def history(key, manifest):
    path = EXPERIMENTS / "logs" / f"{LOG_FILE[key]}.csv"
    log = pd.read_csv(path)
    best = (manifest["proposed"]["best_val_epoch"] if key == PROPOSED_KEY
            else manifest["models"][key]["best_val_epoch"])
    return {"epoch": log["epoch"].astype(int).tolist(), "val_macro_f1": r(log["val_macro_f1"].to_numpy()),
            "train_ce": r(log["train_ce"].to_numpy()), "val_ce": r(log["val_ce"].to_numpy()),
            "train_loss": r(log["train_loss"].to_numpy()) if "train_loss" in log else None,
            "best_epoch": int(best)}


def story(record):
    e1, a1 = record["Curricular units 1st sem (enrolled)"], record["Curricular units 1st sem (approved)"]
    e2, a2 = record["Curricular units 2nd sem (enrolled)"], record["Curricular units 2nd sem (approved)"]
    fees = "fees up to date" if record["Tuition fees up to date"] == 1 else "fees NOT up to date"
    extras = []
    if record["Debtor"] == 1:
        extras.append("debtor")
    if record["Scholarship holder"] == 1:
        extras.append("scholarship")
    if record["Daytime/evening attendance"] == 0:
        extras.append("evening classes")
    tail = (", " + ", ".join(extras)) if extras else ""
    return (f"Passed {int(a1)}/{int(e1)} units in semester 1 and {int(a2)}/{int(e2)} in semester 2; "
            f"{fees}; age {int(record['Age at enrollment'])}{tail}.")


def pick_demo_students(y, probabilities, raw_test, rows, failures, inference_check):
    predicted = {key: p.argmax(1) for key, p in probabilities.items()}
    ours, conf = predicted[PROPOSED_KEY], probabilities[PROPOSED_KEY].max(1)
    all_pred = np.stack([predicted[k] for k in MODEL_ORDER], axis=1)
    agree_all = (all_pred == all_pred[:, :1]).all(axis=1)
    distinct = np.array([len(set(row)) for row in all_pred])
    used, demos = set(), []

    def add(index, ident, title, tag):
        if index is None or int(rows[index]) in used:
            return
        used.add(int(rows[index]))
        record = {k: (int(v) if float(v).is_integer() else round(float(v), 4))
                  for k, v in raw_test.iloc[index].items()}
        demos.append({"id": ident, "title": title, "tag": tag, "actual": CLASS_NAMES[y[index]],
                      "source_row": int(rows[index]), "split": "test", "story": story(record), "record": record})

    def best(mask, score):
        candidates = np.flatnonzero(mask)
        return None if not len(candidates) else int(candidates[np.argmax(score[candidates])])

    default_row = inference_check["samples"]["unseen_student.json"]
    default_index = int(np.flatnonzero(np.asarray(rows) == default_row)[0])
    add(default_index, "at-risk-no-units", "At risk: no units passed", "Correct, confident")
    add(best((y == 2) & agree_all & (ours == 2), conf * (raw_test["Age at enrollment"].to_numpy() < 25)),
        "steady-graduate", "Steady graduate", "Correct, confident")
    resmlp = predicted["resmlp"]
    add(best((y == 1) & (ours == 1) & (resmlp != 1), conf),
        "enrolled-ours-right", "Still enrolled: ours right, Residual MLP wrong", "Proposed wins")
    closeness = -np.abs(conf - 0.45)
    took_units = ((raw_test["Curricular units 1st sem (enrolled)"].to_numpy() > 0)
                  & (raw_test["Curricular units 2nd sem (enrolled)"].to_numpy() > 0))
    add(best((conf < LOW_CONFIDENCE_THRESHOLD) & (y == 1) & took_units, closeness),
        "borderline", "Borderline student", "Low confidence")
    add(best(distinct >= 3, conf), "split-vote", "The five models disagree", "Split vote")
    mature = (raw_test["Age at enrollment"].to_numpy() >= 35) & (raw_test["Daytime/evening attendance"].to_numpy() == 0)
    add(best(mature & (ours == y), conf), "mature-evening", "Mature evening student", "Correct")
    for _, case in failures.iterrows():
        index = int(np.flatnonzero(np.asarray(rows) == int(case["source_row"]))[0])
        add(index, f"failure-{int(case['case'])}",
            f"Failure case {int(case['case'])}: {case['actual']} predicted as {case['predicted']}",
            "Known error")
    return demos


def main():
    torch.set_num_threads(1)
    manifest = read_json(PATHS["manifest"])
    baseline_manifest = load_manifest()
    splits = load_splits(("val", "test"))
    val_x, val_y = splits["val"]
    test_x, test_y = splits["test"]
    features, labels = load_raw()
    test_rows = read_json(SPLIT_FILE)["rows"]["test"]
    raw_test = features.iloc[test_rows].reset_index(drop=True)
    if not np.array_equal(labels[test_rows], test_y):
        raise ValueError("Raw and encoded test rows are not aligned.")

    models = {PROPOSED_KEY: load_proposed_checkpoint(PATHS["proposed"] / "best_model.pt")[0]}
    for key in BASELINES:
        models[key] = reload_checkpoint(key, baseline_manifest)
    probabilities = {key: predict_probabilities(models[key], test_x, logits_only) for key in MODEL_ORDER}
    val_probabilities = {key: predict_probabilities(models[key], val_x, logits_only) for key in MODEL_ORDER}

    master = pd.read_csv(EXPERIMENTS / "lab4_master_comparison.csv")
    per_class = pd.read_csv(EXPERIMENTS / "lab4_per_class_metrics.csv")
    seeds = pd.read_csv(EXPERIMENTS / "lab4_seed_robustness.csv")
    seed_runs = pd.read_csv(EXPERIMENTS / "lab4_seed_robustness_runs.csv")
    model_rows = []
    for key in MODEL_ORDER:
        name = CSV_NAME[key]
        row = master.set_index("model").loc[name]
        summary, classes, confusion = classification_metrics(test_y, probabilities[key])
        if abs(summary["macro_f1"] - row["macro_f1"]) > 1e-9:
            raise ValueError(f"{name}: recomputed Macro-F1 differs from lab4_master_comparison.csv.")
        weights = manifest["proposed"] if key == PROPOSED_KEY else manifest["models"][key]
        robust = seeds.set_index("model").loc[name]
        model_rows.append({
            "key": key, **MODEL_INFO[key], "csv_name": name, "category": row["category"],
            "reference": row["reference"],
            "params": int(weights["params"]), "size_mb": r(weights["bytes"] / 1e6, 3),
            "file": ("saved_models/proposed/" if key == PROPOSED_KEY else "saved_models/baselines/") + (
                "best_model.pt" if key == PROPOSED_KEY else weights["filename"]),
            "sha256": weights["sha256"], "best_val_epoch": int(weights["best_val_epoch"]),
            "epochs_trained": int(weights["epochs_trained"]), "best_val_macro_f1": r(weights["best_val_macro_f1"]),
            "metrics": {k: r(row[k]) for k in (
                "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "roc_auc_ovr",
                "pr_auc_ap", "latency_ms", "latency_ms_min", "latency_ms_max", "dropout_recall", "dropout_f1",
                "enrolled_recall", "enrolled_f1", "graduate_f1", "train_macro_f1", "train_test_macro_f1_gap")},
            "per_class": [{k: (r(v) if k != "class" else v) for k, v in entry.items()} for entry in classes],
            "confusion": confusion.tolist(),
            "seed_robustness": {col: r(robust[col], 6) for col in robust.index if col != "seeds"},
            "seed_runs": frame_records(seed_runs[seed_runs["model"] == name].drop(columns="model")),
            "curves": curves(test_y, probabilities[key]),
            "calibration": calibration(test_y, probabilities[key]),
            "selective_test": selective(test_y, probabilities[key]),
            "selective_val": selective(val_y, val_probabilities[key]),
            "history": history(key, manifest),
        })

    proposed = models[PROPOSED_KEY]
    with torch.inference_mode():
        _, details = proposed(torch.from_numpy(test_x), return_details=True)
    relevance = attention_rollout(details["attention"]).numpy()
    gate = details["gate"].mean(dim=1).numpy()
    group_names = list(SEMANTIC_GROUPS)
    attention = {
        "groups": [GROUP_SHORT_NAMES[g] for g in group_names],
        "by_actual_class": {name: r(relevance[test_y == c].mean(axis=0)) for c, name in enumerate(CLASS_NAMES)},
        "gate_mean_by_actual_class": {name: r(gate[test_y == c].mean()) for c, name in enumerate(CLASS_NAMES)},
    }

    ablation_table = pd.read_csv(EXPERIMENTS / "lab4_ablation_table.csv")
    ablation_multi = pd.read_csv(EXPERIMENTS / "lab4_ablation_multiseed.csv")
    ablation_runs = pd.read_csv(EXPERIMENTS / "lab4_ablation_runs.csv")
    failures = pd.read_csv(EXPERIMENTS / "lab4_failure_cases.csv")
    inference_check = read_json(EXPERIMENTS / "lab4_inference_check.json")
    split = read_json(EXPERIMENTS / "split_verification.json")
    shapes = pd.read_csv(EXPERIMENTS / "lab4_architecture_shapes.csv")
    cross = pd.read_csv(EXPERIMENTS / "final_cross_validation.csv")

    failure_rows = []
    for _, case in failures.iterrows():
        index = int(np.flatnonzero(np.asarray(test_rows) == int(case["source_row"]))[0])
        failure_rows.append({
            "case": int(case["case"]), "source_row": int(case["source_row"]), "actual": case["actual"],
            "predicted": case["predicted"], "confidence": r(case["confidence"]), "p_actual": r(case["p_actual"]),
            "baselines_wrong": int(case["baselines_wrong"]), "baseline_predictions": case["baseline_predictions"],
            "train_neighbours_D_E_G": case["train_neighbours_D_E_G"],
            "top_shap_for_prediction": case["top_shap_for_prediction"],
            "top_shap_against_prediction": case["top_shap_against_prediction"],
            "record": {k: (int(v) if float(v).is_integer() else r(v)) for k, v in raw_test.iloc[index].items()},
        })
    root_causes = read_json(ROOT / "docs" / "lab4_failure_root_causes.json")

    dashboard = {
        "generated_by": "src/export_dashboard.py",
        "test_rows": int(len(test_y)),
        "classes": list(CLASS_NAMES),
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "models": model_rows,
        "bootstrap": read_json(EXPERIMENTS / "lab4_bootstrap.json"),
        "ablation": {
            "variants": [{"variant": key, **{k: v for k, v in spec.items() if k != "label"},
                          "label": spec["label"]} for key, spec in VARIANTS.items()],
            "seed42": frame_records(ablation_table),
            "multiseed": frame_records(ablation_multi),
            "runs": frame_records(ablation_runs[["variant", "seed", "params", "best_val_epoch", "val_macro_f1",
                                                 "accuracy", "macro_f1", "roc_auc_ovr", "pr_auc_ap",
                                                 "enrolled_recall", "dropout_recall", "enrolled_f1"]]),
            # the ablation study uses the Lab 4 network, without the study-progress inputs
            "architecture_shapes": frame_records(pd.read_csv(EXPERIMENTS / "lab4_ablation_architecture_shapes.csv")),
        },
        "final_training": {
            "teachers": CONFIG["self_distillation"]["teacher_folds"] * CONFIG["self_distillation"]["teacher_repeats"],
            **CONFIG["self_distillation"],
            "progress_features": manifest["proposed"]["progress_features"],
            "before": "SG-FusionNet, Lab 4 training", "after": "SG-FusionNet, final",
            "students": int(len(labels) - len(test_y)),
            "cross_validation": frame_records(cross, 6),
            "classical": frame_records(pd.read_csv(EXPERIMENTS / "final_classical_reference.csv"), 6),
        },
        "validation_tuning": frame_records(pd.read_csv(EXPERIMENTS / "lab4_validation_tuning.csv")),
        "attention": attention,
        "shap_global": frame_records(pd.read_csv(EXPERIMENTS / "lab4_shap_global.csv").head(15)),
        "architecture_shapes": frame_records(shapes),
        "failure_cases": failure_rows,
        "failure_root_causes": root_causes,
        "dataset": {
            "name": "UCI 697: Predict students' dropout and academic success",
            "students": int(len(labels)), "raw_features": 36, "encoded_features": int(test_x.shape[1]),
            "split_counts": split["split_counts"], "seed": split["seed"],
            "overlap": split["matching_raw_rows_across_splits"],
        },
        "literature": read_json(ROOT / "docs" / "literature.json"),
        "test_set": {
            "rows": [int(v) for v in test_rows],
            "actual": [CLASS_NAMES[c] for c in test_y],
            "fields": list(raw_test.columns),
            "records": [[int(v) if float(v).is_integer() else round(float(v), 4) for v in row]
                        for row in raw_test.to_numpy()],
            "probabilities": {key: np.round(probabilities[key], 3).tolist() for key in MODEL_ORDER},
            # The answer of each model from the unrounded probabilities: rounding to 3 decimals can
            # make two classes look tied, so the pages count with these, not with the rounded values.
            "predicted": {key: probabilities[key].argmax(axis=1).tolist() for key in MODEL_ORDER},
        },
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(dashboard, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    demos = pick_demo_students(test_y, probabilities, raw_test, test_rows, failures, inference_check)
    write_json(DEMO_FILE, {"description": "Held-out TEST-split students for the live demo. The models never "
                                          "saw them during training, tuning or checkpoint selection.",
                           "students": demos})
    size = OUTPUT.stat().st_size / 1024
    print(f"Wrote {OUTPUT.relative_to(ROOT).as_posix()} ({size:.0f} KB) and "
          f"{DEMO_FILE.relative_to(ROOT).as_posix()} ({len(demos)} students).")
    for row in model_rows:
        sel = row["selective_val"]["at_threshold"]
        print(f"  {row['name']:<13} Macro-F1 {row['metrics']['macro_f1']:.4f}  ECE {row['calibration']['ece']:.3f}  "
              f"val flagged {sel['flagged_share']:.2f} (acc {sel['accuracy_flagged']}) vs {sel['accuracy_confident']}")
    print("Demo students:", ", ".join(f"{d['id']}={d['actual']}" for d in demos))


if __name__ == "__main__":
    main()
