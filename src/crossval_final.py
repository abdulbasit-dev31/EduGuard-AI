"""Does the final training really help? Five-fold cross-validation without the test split.

Run from the project root:  python -m src.crossval_final [--workers 6] [--classical-only]

The 3,760 students of the training and validation splits are divided into five parts. Each part is
scored once by models that never saw it; inside the other four parts 15 % decide when to stop. The
preprocessor is fitted again in every fold. The 664 test students are dropped right after loading.

Compared, with the same seeds:
  MLP, Residual MLP, 1D-CNN      the Lab 3 recipe (plain cross-entropy, best epoch)
  SG-FusionNet, Lab 4 training   the Lab 4 recipe (src/train_proposed.py)
  SG-FusionNet, + progress/avg   study-progress inputs and averaged weights, no teachers
  SG-FusionNet, final            plus self-distillation (src/self_distillation.py)
  MLP, same extra training       an MLP that gets all three extras, as a control

Outside the comparison of neural networks, two classical methods are scored on the same folds as a
reference point: gradient boosted trees, with and without balanced class weights.

Outputs: experiments/final_cross_validation.csv, experiments/final_cross_validation_runs.csv and
experiments/final_classical_reference.csv
"""

import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from src.baselines.models import build_model
from src.common import CONFIG, PATHS, read_json
from src.data_pipeline import CATEGORICAL, SPLIT_FILE, load_raw
from src.proposed_model import StudyProgress, build_proposed_model, model_config, progress_settings
from src.losses import build_objective
from src.self_distillation import RECIPE, combine, fit, probabilities, teacher_jobs


FOLDS, SEEDS = 5, (42, 43, 44, 45)
MODELS = {   # name: (network, progress inputs, averaged weights, teachers)
    "MLP": ("mlp", False, False, False),
    "Residual MLP": ("resmlp", False, False, False),
    "1D-CNN": ("cnn1d", False, False, False),
    "SG-FusionNet, Lab 4 training": ("sg", False, False, False),
    "SG-FusionNet, + progress/avg": ("sg", True, True, False),
    "SG-FusionNet, final": ("sg", True, True, True),
    "MLP, same extra training": ("mlp", True, True, True),
}
_FOLDS = {}


def development_rows():
    features, labels = load_raw()
    rows = read_json(SPLIT_FILE)["rows"]
    keep = np.array(sorted(rows["train"] + rows["val"]))
    return features.iloc[keep].reset_index(drop=True), labels[keep]


def fold_data(number):
    """Encoded matrix, labels, row sets and network settings of one fold (cached per process)."""
    if number in _FOLDS:
        return _FOLDS[number]
    features, labels = development_rows()
    splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=7)
    inside, scored = list(splitter.split(features, labels))[number]
    train, stop = train_test_split(inside, test_size=0.15, stratify=labels[inside], random_state=number)
    numeric = [name for name in features if name not in CATEGORICAL]
    encoder = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("nominal", OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=False,
                                  min_frequency=CONFIG["preprocessing"]["min_category_frequency"]), CATEGORICAL)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # rare codes of a held-out fold are unknown on purpose
        encoder.fit(features.iloc[train])
        matrix = np.ascontiguousarray(encoder.transform(features), dtype=np.float32)
    names = encoder.get_feature_names_out().tolist()
    schema = {"raw_features": features.columns.tolist(), "numeric_features": numeric,
              "nominal_features": CATEGORICAL, "encoded_features": names, "input_dim": len(names),
              "class_order": ["Dropout", "Enrolled", "Graduate"]}
    progress = progress_settings(schema, encoder.named_transformers_["numeric"], matrix[train])
    _FOLDS[number] = matrix, labels, (train, stop, scored), schema, progress
    return _FOLDS[number]


class WithProgress(nn.Module):
    """Any baseline behind the same study-progress step."""

    def __init__(self, key, columns, progress):
        super().__init__()
        self.progress = StudyProgress(progress)
        self.network = build_model(key, columns + len(progress["names"]))

    def forward(self, features):
        return self.network(self.progress(features))


def recipe(name, number, train_labels):
    """build(), objective and weight-average decay for one compared model."""
    network, with_progress, averaged, _ = MODELS[name]
    *_, schema, progress = fold_data(number)
    decay = RECIPE["weight_average_decay"] if averaged else 0.0
    if network == "sg":
        config = model_config(schema, CONFIG["proposed"], "A_full", progress if with_progress else None)
        return (lambda: build_proposed_model(config)), build_objective(config, train_labels), decay
    if with_progress:
        return (lambda: WithProgress(network, schema["input_dim"], progress)), nn.CrossEntropyLoss(), decay
    return (lambda: build_model(network, schema["input_dim"])), nn.CrossEntropyLoss(), decay


def teach(job):
    name, number, seed, fitted, left_out = job
    matrix, labels, (train, _, _), *_ = fold_data(number)
    x, y = matrix[train], labels[train]
    build, objective, decay = recipe(name, number, y[fitted])
    model, *_ = fit(build, objective, (x[fitted], y[fitted]), (x[left_out], y[left_out]), seed, decay=decay)
    return left_out, probabilities(model, x[left_out])


def score(job):
    name, number, seed, soft = job
    started = time.perf_counter()
    matrix, labels, (train, stop, scored), *_ = fold_data(number)
    build, objective, decay = recipe(name, number, labels[train])
    model, _, epoch, _ = fit(build, objective, (matrix[train], labels[train]), (matrix[stop], labels[stop]), seed,
                             soft=soft, alpha=RECIPE["teacher_weight"] if soft is not None else 0.0, decay=decay)
    return {"model": name, "fold": number, "seed": seed, "best_epoch": epoch,
            **measure(labels[scored], probabilities(model, matrix[scored]).astype(float)),
            "seconds": round(time.perf_counter() - started, 1)}


def measure(truth, p):
    p = p / p.sum(axis=1, keepdims=True)
    guess, sure = p.argmax(axis=1), p.max(axis=1) >= 0.6
    recall = recall_score(truth, guess, average=None, labels=[0, 1, 2])
    return {"accuracy": accuracy_score(truth, guess), "macro_f1": f1_score(truth, guess, average="macro"),
            "roc_auc_ovr": roc_auc_score(truth, p, multi_class="ovr"), "log_loss": log_loss(truth, p),
            "dropout_recall": recall[0], "enrolled_recall": recall[1], "graduate_recall": recall[2],
            "share_sure": sure.mean(), "accuracy_when_sure": (guess == truth)[sure].mean()}


def classical_reference():
    """Gradient boosting has no stopping set, so it learns from all students outside the scored fold."""
    rows = []
    for name, weights in (("Gradient boosting", None), ("Gradient boosting, balanced classes", "balanced")):
        for number in range(FOLDS):
            matrix, labels, (train, stop, scored), *_ = fold_data(number)
            learn = np.concatenate([train, stop])
            trees = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                   l2_regularization=1.0, class_weight=weights, random_state=0)
            trees.fit(matrix[learn], labels[learn])
            rows.append({"model": name, "fold": number, **measure(labels[scored], trees.predict_proba(matrix[scored]))})
    table = pd.DataFrame(rows).drop(columns="fold").groupby("model", sort=False).mean()
    table.reset_index().to_csv(PATHS["experiments"] / "final_classical_reference.csv", index=False)
    print(table.round(4).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--classical-only", action="store_true", help="only the two reference rows")
    args = parser.parse_args()
    classical_reference()
    if args.classical_only:
        return
    started = time.perf_counter()
    taught = [name for name, spec in MODELS.items() if spec[3]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = []
        for name in taught:
            for number in range(FOLDS):
                _, labels, (train, _, _), *_ = fold_data(number)
                jobs += [((name, number), (name, number, *teacher)) for teacher in teacher_jobs(labels[train], SEEDS[0])]
        opinions = list(pool.map(teach, [job for _, job in jobs]))
        soft = {}
        for key in dict.fromkeys(owner for owner, _ in jobs):
            mine = [opinion for (owner, _), opinion in zip(jobs, opinions) if owner == key]
            soft[key] = combine(mine, len(fold_data(key[1])[2][0]))
        print(f"{len(jobs)} teachers trained in {time.perf_counter() - started:.0f}s", flush=True)
        runs = pd.DataFrame(list(pool.map(score, [
            (name, number, seed, soft.get((name, number)))
            for seed in SEEDS for name in MODELS for number in range(FOLDS)])))
    runs.to_csv(PATHS["experiments"] / "final_cross_validation_runs.csv", index=False)
    metrics = [c for c in runs.columns if c not in ("model", "fold", "seed", "best_epoch", "seconds")]
    by_seed = runs.groupby(["model", "seed"])[metrics].mean()          # each student counted once per seed
    table = by_seed.groupby("model").agg(["mean", "std"]).loc[list(MODELS)]
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    table.insert(0, "runs", runs.groupby("model").size())
    final = runs[runs["model"] == "SG-FusionNet, final"].set_index(["fold", "seed"])
    for metric in ("macro_f1", "accuracy"):
        table[f"final_better_{metric}"] = [
            int((final[metric] > runs[runs["model"] == name].set_index(["fold", "seed"])[metric]).sum())
            for name in table.index]
    table.reset_index().to_csv(PATHS["experiments"] / "final_cross_validation.csv", index=False)
    print(table[["macro_f1_mean", "macro_f1_std", "accuracy_mean", "accuracy_std", "roc_auc_ovr_mean",
                 "enrolled_recall_mean", "accuracy_when_sure_mean", "final_better_macro_f1",
                 "final_better_accuracy"]].round(4).to_string())
    print(f"{len(runs)} scored runs in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
