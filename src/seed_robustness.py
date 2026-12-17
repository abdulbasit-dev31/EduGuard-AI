"""Seed-robustness comparison: every model trained with seeds 42-46 under one protocol.

Run from the project root:  python -m src.seed_robustness [--workers 4] [--reuse-baselines]

One test set of 664 students and one seed give a noisy ranking. This module
retrains the four Lab 3 baselines with the same five seeds as the final
SG-FusionNet (src/self_distillation.py) and scores every run with
src/metrics.py on the locked test split. The Lab 4 training of SG-FusionNet
(variant A of the ablation) is listed as well, for comparison. With
--reuse-baselines the stored baseline rows are kept: their training has not
changed. The baseline weights from these extra
runs are temporary; the Lab 3 checkpoints in saved_models/baselines/ are not
touched. Outputs:
  experiments/lab4_seed_robustness_runs.csv
  experiments/lab4_seed_robustness.csv     mean and std per model
"""

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.baselines.models import BASELINES, build_model, logits_only
from src.baselines.train_baselines import set_seed, validation_metrics
from src.common import CONFIG, PATHS
from src.data_pipeline import load_splits
from src.metrics import classification_metrics, predict_probabilities
from src.proposed_model import load_proposed_checkpoint
from src.self_distillation import VARIANT


OURS, LAB4 = "SG-FusionNet (ours)", "SG-FusionNet, Lab 4 training"
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "roc_auc_ovr", "pr_auc_ap")
_SPLITS = None


def train_baseline(key, seed, folder):
    """The Lab 3 training loop (src/baselines/train_baselines.py) for one model and seed."""
    global _SPLITS
    if _SPLITS is None:
        _SPLITS = load_splits(("train", "val", "test"))
    settings = CONFIG["training"]
    torch.set_num_threads(settings["cpu_threads"])
    train_x, train_y = _SPLITS["train"]
    val_x, val_y = _SPLITS["val"]
    train = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    val_loader = DataLoader(TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y)),
                            batch_size=settings["batch_size"])
    objective = nn.CrossEntropyLoss()
    set_seed(seed)
    loader = DataLoader(train, batch_size=settings["batch_size"], shuffle=True,
                        drop_last=len(train) % settings["batch_size"] == 1,
                        generator=torch.Generator().manual_seed(seed))
    model = build_model(key, train_x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=settings["scheduler_factor"], patience=settings["scheduler_patience"])
    path = Path(folder) / f"{key}_seed{seed}.pt"
    best_score, best_epoch = -1.0, 0
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            result = model(features)
            loss = objective(logits_only(result), labels)
            if key == "tabnet":
                loss = loss + settings["tabnet_sparsity"] * result[1]
            loss.backward()
            optimizer.step()
        _, score = validation_metrics(model, val_loader, objective)
        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save(model.state_dict(), path)
        scheduler.step(score)
        if epoch - best_epoch >= settings["early_stopping_patience"]:
            break
    model.load_state_dict(torch.load(path, weights_only=True))
    test_x, test_y = _SPLITS["test"]
    summary, per_class, _ = classification_metrics(test_y, predict_probabilities(model, test_x, logits_only))
    per = {entry["class"]: entry for entry in per_class}
    return {"model": BASELINES[key][0], "seed": seed, "best_val_epoch": best_epoch,
            "val_macro_f1": best_score, **{m: summary[m] for m in METRICS},
            "enrolled_f1": per["Enrolled"]["f1"], "enrolled_recall": per["Enrolled"]["recall"]}


def run(job):
    return train_baseline(*job)


def score_final(seeds):
    """The final SG-FusionNet of every seed on the test split."""
    test_x, test_y = load_splits(("test",))["test"]
    for seed in seeds:
        model, checkpoint = load_proposed_checkpoint(PATHS["ablations"] / f"{VARIANT}_seed{seed}.pt")
        summary, per_class, _ = classification_metrics(test_y, predict_probabilities(model, test_x, logits_only))
        enrolled = next(entry for entry in per_class if entry["class"] == "Enrolled")
        yield {"model": OURS, "seed": seed, "best_val_epoch": checkpoint["best_epoch"],
               "val_macro_f1": checkpoint["best_val_macro_f1"], **{m: summary[m] for m in METRICS},
               "enrolled_f1": enrolled["f1"], "enrolled_recall": enrolled["recall"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reuse-baselines", action="store_true")
    args = parser.parse_args()
    seeds = CONFIG["proposed"]["ablation_seeds"]
    experiments = PATHS["experiments"]
    names = [label for label, _, _ in BASELINES.values()]
    if args.reuse_baselines:
        stored = pd.read_csv(experiments / "lab4_seed_robustness_runs.csv")
        baseline_runs = stored[stored["model"].isin(names)]
        if len(baseline_runs) != len(names) * len(seeds):
            raise ValueError("The stored baseline runs are incomplete; run without --reuse-baselines.")
    else:
        with tempfile.TemporaryDirectory() as folder:
            jobs = [(key, seed, folder) for key in BASELINES for seed in seeds]
            print(f"Retraining 4 baselines x {len(seeds)} seeds = {len(jobs)} runs", flush=True)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                baseline_runs = pd.DataFrame(list(pool.map(run, jobs)))
    lab4 = pd.read_csv(experiments / "lab4_ablation_runs.csv")
    lab4 = lab4[lab4["variant"] == "A_full"].assign(model=LAB4)
    final = pd.DataFrame(list(score_final(seeds)))
    runs = pd.concat([part[baseline_runs.columns] for part in (baseline_runs, lab4, final)], ignore_index=True)
    runs.to_csv(experiments / "lab4_seed_robustness_runs.csv", index=False)
    tracked = ["val_macro_f1", *METRICS, "enrolled_f1", "enrolled_recall"]
    order = names + [LAB4, OURS]
    summary = runs.groupby("model")[tracked].agg(["mean", "std"]).loc[order]
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "seeds", runs.groupby("model").size().loc[order])
    summary.reset_index().to_csv(experiments / "lab4_seed_robustness.csv", index=False)
    print(summary[["macro_f1_mean", "macro_f1_std", "accuracy_mean", "roc_auc_ovr_mean",
                   "enrolled_f1_mean"]].round(4).to_string())


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    main()
