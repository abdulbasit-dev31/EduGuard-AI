"""Final training of SG-FusionNet: a group of networks teaches one network.

Run from the project root:  python -m src.self_distillation [--workers 4]

The architecture and the data are those of Lab 4. Only the training split is fitted and only
the validation split selects the epoch; the test split is never read here. Three things are new:

1. Study progress.  Ten ratios and differences are computed from eight of the 129 columns
   (StudyProgress in src/proposed_model.py).
2. Averaged weights.  The saved network is a running average of the weights during training
   (decay 0.99), which is less dependent on the last few batches.
3. Self-distillation.  Fifteen SG-FusionNets are trained first: the training split is cut into five
   parts, three times, and each network leaves one part out. So every training student gets
   three opinions from networks that never saw that student. The final network learns half from
   the true label (class-balanced focal loss) and half from the average opinion. A student whose
   teachers say "50 % Enrolled, 45 % Graduate" teaches more than the bare label, and a
   wrong or unlucky label does less harm. The teachers are then thrown away.

See Hinton et al. (2015) for distillation and Furlanello et al. (ICML 2018) for self-distillation.
How the recipe was chosen: src/crossval_final.py (cross-validation without the test split).

Outputs:
  saved_models/proposed/best_model.pt                    the model of the web app (seed 42)
  saved_models/ablations/F_distilled_seed<seed>.pt       the same recipe repeated with seeds 42-46
  experiments/logs/proposed.csv                          per-epoch history of seed 42
  saved_models/weights_manifest.json                     "proposed" and "distilled_seeds" entries
"""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch.nn import functional as F

from src.baselines.checkpoints import provenance
from src.common import CLASS_NAMES, CONFIG, PATHS, read_json, sha256
from src.data_pipeline import ARTIFACTS, PREPROCESSOR_FILE, SCHEMA_FILE, load_splits
from src.losses import build_objective, class_balanced_weights
from src.proposed_model import build_proposed_model, count_parameters, model_config, progress_settings
from src.train_proposed import (
    BEST_MODEL, PREPROCESSOR_FILES, environment, save_background, save_checkpoint, set_seed, update_manifest,
)


VARIANT = "F_distilled"
RECIPE = CONFIG["self_distillation"]


@torch.inference_mode()
def probabilities(model, matrix):
    model.eval()
    return model(torch.from_numpy(matrix)).softmax(dim=1).numpy()


class AveragedWeights:
    """Exponential moving average of a network's weights. The average starts fast and settles at `decay`."""

    def __init__(self, model, decay):
        self.model, self.decay, self.steps = copy.deepcopy(model), decay, 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        decay = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for mine, new in zip(self.model.state_dict().values(), model.state_dict().values()):
            if mine.is_floating_point():
                mine.lerp_(new, 1 - decay)
            else:
                mine.copy_(new)


def fit(build, objective, train, held_out, seed, soft=None, alpha=0.0, decay=0.99):
    """Train one network and return (averaged network, history, best epoch, best Macro-F1).

    build() creates the network; objective(logits, labels) is its loss on the true labels. With `soft`
    (one row of teacher probabilities per training student) the loss is
    (1 - alpha) * objective + alpha * cross-entropy against the teachers. The optimizer, batch size,
    schedule and early stopping are the shared Lab 3 protocol.
    """
    settings = CONFIG["training"]
    torch.set_num_threads(1)
    set_seed(seed)
    features, labels = (torch.from_numpy(np.ascontiguousarray(part)) for part in train)
    held_x, held_y = held_out
    model = build()
    average = AveragedWeights(model, decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=settings["scheduler_factor"], patience=settings["scheduler_patience"])
    if soft is not None:
        soft = torch.as_tensor(soft, dtype=torch.float32)
    history, best_score, best_epoch, best_state = [], -1.0, 0, None
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        loss_sum = ce_sum = seen = 0
        for batch in torch.randperm(len(labels)).split(settings["batch_size"]):
            if len(batch) < 2:            # BatchNorm (in the MLP of crossval_final.py) needs two rows
                continue
            logits = model(features[batch])
            loss = objective(logits, labels[batch])
            if soft is not None:
                teacher_loss = -(soft[batch] * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                loss = (1 - alpha) * loss + alpha * teacher_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            average.update(model)
            loss_sum += loss.item() * len(batch)
            ce_sum += F.cross_entropy(logits.detach(), labels[batch], reduction="sum").item()
            seen += len(batch)
        scores = probabilities(average.model, held_x)
        score = float(f1_score(held_y, scores.argmax(axis=1), average="macro", zero_division=0))
        val_ce = float(-np.log(np.clip(scores[np.arange(len(held_y)), held_y], 1e-12, None)).mean())
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "train_ce": ce_sum / seen,
                        "val_ce": val_ce, "val_macro_f1": score,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        if score > best_score:
            best_score, best_epoch, best_state = score, epoch, copy.deepcopy(average.model.state_dict())
        scheduler.step(score)
        if epoch - best_epoch >= settings["early_stopping_patience"]:
            break
    average.model.load_state_dict(best_state)
    return average.model.eval(), history, best_epoch, best_score


def teacher_jobs(labels, seed):
    """(teacher seed, rows to fit, rows left out) for every teacher."""
    for repeat in range(RECIPE["teacher_repeats"]):
        folds = StratifiedKFold(RECIPE["teacher_folds"], shuffle=True, random_state=100 * seed + repeat)
        for number, (fitted, left_out) in enumerate(folds.split(np.zeros(len(labels)), labels)):
            yield 1000 * seed + 10 * repeat + number, fitted, left_out


def sg_builder(config, train_labels):
    return (lambda: build_proposed_model(config)), build_objective(config, train_labels)


def train_teacher(job):
    """Opinions of one teacher about the students it never saw."""
    config, train, seed, fitted, left_out = job
    x, y = train
    build, objective = sg_builder(config, y[fitted])
    model, *_ = fit(build, objective, (x[fitted], y[fitted]), (x[left_out], y[left_out]), seed,
                    decay=RECIPE["weight_average_decay"])
    return left_out, probabilities(model, x[left_out])


def combine(opinions, rows):
    """Average the opinions per student: [rows, classes]."""
    total = np.zeros((rows, len(CLASS_NAMES)))
    for left_out, scores in opinions:
        total[left_out] += scores
    return (total / RECIPE["teacher_repeats"]).astype(np.float32)


def train_student(job):
    config, train, val, soft, seed, path, log_path = job
    started = perf_counter()
    build, objective = sg_builder(config, train[1])
    model, history, best_epoch, best_score = fit(
        build, objective, train, val, seed, soft=soft, alpha=RECIPE["teacher_weight"],
        decay=RECIPE["weight_average_decay"])
    path = Path(path)
    save_checkpoint(path, model, config, seed, best_epoch, best_score, provenance())
    if log_path:
        pd.DataFrame(history).to_csv(log_path, index=False)
    return {
        "model": config["architecture"], "variant": config["variant"], "framework": "PyTorch",
        "framework_version": str(torch.__version__), "params": count_parameters(model),
        "bytes": path.stat().st_size, "size_mb": path.stat().st_size / 1_000_000, "seed": seed,
        "best_val_epoch": best_epoch, "best_val_macro_f1": best_score, "epochs_trained": len(history),
        "train_seconds": round(perf_counter() - started, 1), "sha256": sha256(path),
    }


def final_config(train_x):
    schema = read_json(SCHEMA_FILE)
    scaler = joblib.load(PREPROCESSOR_FILE).named_transformers_["numeric"]
    config = model_config(schema, CONFIG["proposed"], "A_full", progress_settings(schema, scaler, train_x))
    return {**config, "variant": VARIANT}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    primary, seeds = CONFIG["seed"], CONFIG["proposed"]["ablation_seeds"]
    splits = load_splits(("train", "val"))
    train, val = splits["train"], splits["val"]
    config = final_config(train[0])
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(seed, (config, train, *teacher)) for seed in seeds for teacher in teacher_jobs(train[1], seed)]
        print(f"{len(jobs)} teachers ({len(jobs) // len(seeds)} per seed) ...", flush=True)
        opinions = list(pool.map(train_teacher, [job for _, job in jobs]))
        students = []
        for seed in seeds:
            mine = [opinion for (owner, _), opinion in zip(jobs, opinions) if owner == seed]
            path = PATHS["ablations"] / f"{VARIANT}_seed{seed}.pt"
            log = PATHS["experiments"] / "logs" / ("proposed.csv" if seed == primary else f"ablations/{VARIANT}_seed{seed}.csv")
            students.append((config, train, val, combine(mine, len(train[1])), seed, str(path), str(log)))
        print(f"teachers done after {perf_counter() - started:.0f}s; training {len(seeds)} final networks", flush=True)
        records = list(pool.map(train_student, students))
    total = round(perf_counter() - started, 1)

    by_seed = {record["seed"]: record for record in records}
    for seed, record in by_seed.items():
        print(f"  seed {seed}: best epoch {record['best_val_epoch']}/{record['epochs_trained']} | "
              f"validation Macro-F1 {record['best_val_macro_f1']:.4f}", flush=True)
    source = PATHS["ablations"] / f"{VARIANT}_seed{primary}.pt"
    BEST_MODEL.write_bytes(source.read_bytes())
    save_background(train[0], CONFIG["proposed"]["shap_background_rows"], primary)
    weights = class_balanced_weights(np.bincount(train[1], minlength=len(CLASS_NAMES)), config["class_balance_beta"])
    update_manifest("proposed", {
        **by_seed[primary],
        "path": "saved_models/proposed/best_model.pt",
        "filename": "best_model.pt",
        "config": {key: value for key, value in config.items() if key not in ("groups", "progress")},
        "progress_features": config["progress"]["names"],
        "group_sizes": [len(group) for group in config["groups"]],
        "class_balanced_weights": dict(zip(CLASS_NAMES, weights.round(6).tolist())),
        "training_protocol": {key: CONFIG["training"][key] for key in (
            "max_epochs", "learning_rate", "weight_decay", "batch_size", "early_stopping_patience",
            "scheduler_patience", "scheduler_factor")},
        "self_distillation": RECIPE,
        "train_seconds_all_seeds_with_teachers": total,
        "provenance": provenance(),
        "preprocessors": {name: sha256(ARTIFACTS / name) for name in PREPROCESSOR_FILES},
        "environment": environment(),
    })
    update_manifest("distilled_seeds", {
        f"{VARIANT}_seed{seed}": {"filename": f"saved_models/ablations/{VARIANT}_seed{seed}.pt", **{
            key: record[key] for key in ("params", "bytes", "best_val_epoch", "best_val_macro_f1",
                                         "epochs_trained", "sha256")}}
        for seed, record in by_seed.items()})
    print(f"Saved best_model.pt ({by_seed[primary]['params']:,} parameters, seed {primary}) in {total:.0f}s.")


if __name__ == "__main__":
    main()
