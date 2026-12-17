"""Lab 4 training: fit EduGuard SG-FusionNet under the Lab 3 protocol.

Run from the project root:  python -m src.train_proposed

The optimizer (AdamW, lr 1e-3, weight decay 1e-4), batch size 128, the
ReduceLROnPlateau schedule, early stopping on validation Macro-F1 (patience
25, at most 200 epochs) and seed 42 are the same as for the four baselines.
Only the architecture and the loss differ. The web app serves the network of
src/self_distillation.py, which adds the Lab Terminal training on top. Outputs:

  saved_models/proposed/lab4_model.pt              best validation checkpoint
  saved_models/preprocessors/shap_background.npy   reference rows for SHAP
  saved_models/weights_manifest.json               new "proposed_lab4" entry
  experiments/logs/lab4_proposed.csv               per-epoch history
"""

import io
import platform
import random
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.baselines.checkpoints import provenance
from src.common import CLASS_MAP, CLASS_NAMES, CONFIG, PATHS, ROOT
from src.common import read_json, replace_bytes, sha256, write_json
from src.data_pipeline import ARTIFACTS, PREPROCESSOR_FILE, SCHEMA_FILE, load_splits
from src.losses import build_objective, class_balanced_weights
from src.proposed_model import build_proposed_model, count_parameters, model_config


LAB4_MODEL = PATHS["proposed"] / "lab4_model.pt"          # the network as submitted for Lab 4
BEST_MODEL = PATHS["proposed"] / "best_model.pt"
BACKGROUND_FILE = ARTIFACTS / "shap_background.npy"
PREPROCESSOR_FILES = ("preprocessor.pkl", "feature_schema.json", "class_map.json", "shap_background.npy")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def environment():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": str(torch.__version__),
    }


@torch.inference_mode()
def validation_metrics(model, loader):
    """Plain cross-entropy (comparable with the baseline logs) and Macro-F1."""
    model.eval()
    objective = nn.CrossEntropyLoss(reduction="sum")
    loss_sum, predictions, targets = 0.0, [], []
    for features, labels in loader:
        logits = model(features)
        loss_sum += objective(logits, labels).item()
        predictions.extend(logits.argmax(dim=1).tolist())
        targets.extend(labels.tolist())
    score = f1_score(
        targets, predictions, labels=list(CLASS_MAP.values()), average="macro", zero_division=0
    )
    return loss_sum / len(targets), float(score)


def save_checkpoint(path, model, config, seed, epoch, score, source):
    data = {
        "state_dict": model.state_dict(),
        "config": config,
        "classes": list(CLASS_NAMES),
        "seed": seed,
        "best_epoch": epoch,
        "best_val_macro_f1": score,
        "provenance": source,
    }
    stream = io.BytesIO()
    torch.save(data, stream)
    replace_bytes(path, stream.getvalue())


def train_model(config, splits, seed, path, log_path=None, verbose=True):
    """Train one SG-FusionNet variant and keep the best validation checkpoint."""
    settings = CONFIG["training"]
    torch.set_num_threads(settings["cpu_threads"])
    train_x, train_y = splits["train"]
    val_x, val_y = splits["val"]
    batch_size = settings["batch_size"]
    train = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y)), batch_size=batch_size
    )
    set_seed(seed)
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True,
        drop_last=len(train) % batch_size == 1,
        generator=torch.Generator().manual_seed(seed),
    )
    model = build_proposed_model(config)
    objective = build_objective(config, train_y)
    cross_entropy = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=settings["scheduler_factor"],
        patience=settings["scheduler_patience"],
    )
    source = provenance()
    history, best_score, best_epoch = [], -1.0, 0
    started = perf_counter()
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        loss_sum = ce_sum = 0.0
        seen = 0
        for features, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = objective(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            ce_sum += cross_entropy(logits.detach(), labels).item() * len(labels)
            seen += len(labels)
        val_ce, score = validation_metrics(model, val_loader)
        if not np.isfinite([loss_sum, ce_sum, val_ce, score]).all():
            raise FloatingPointError(f"Non-finite values at epoch {epoch} ({config['variant']}).")
        history.append({
            "epoch": epoch, "train_loss": loss_sum / seen, "train_ce": ce_sum / seen,
            "val_ce": val_ce, "val_macro_f1": score,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })
        if score > best_score:
            best_score, best_epoch = score, epoch
            save_checkpoint(path, model, config, seed, best_epoch, best_score, source)
        scheduler.step(score)
        if epoch - best_epoch >= settings["early_stopping_patience"]:
            break
    elapsed = perf_counter() - started
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(log_path, index=False)
    size = path.stat().st_size
    record = {
        "model": config["architecture"],
        "variant": config["variant"],
        "filename": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
        "framework": "PyTorch",
        "framework_version": str(torch.__version__),
        "params": count_parameters(model),
        "bytes": size,
        "size_mb": size / 1_000_000,
        "seed": seed,
        "best_val_epoch": best_epoch,
        "best_val_macro_f1": best_score,
        "epochs_trained": len(history),
        "train_seconds": round(elapsed, 1),
        "sha256": sha256(path),
    }
    if verbose:
        print(f"  {config['variant']} seed {seed}: best epoch {best_epoch}/{len(history)} | "
              f"validation Macro-F1 {best_score:.4f} | {elapsed:.0f}s", flush=True)
    return record


def save_background(train_x, rows, seed):
    """Store a fixed random sample of encoded training rows as the SHAP reference."""
    chosen = np.sort(np.random.default_rng(seed).choice(len(train_x), size=rows, replace=False))
    stream = io.BytesIO()
    np.save(stream, train_x[chosen].astype(np.float32))
    replace_bytes(BACKGROUND_FILE, stream.getvalue())
    return chosen


def update_manifest(key, value):
    manifest = read_json(PATHS["manifest"])
    manifest[key] = value
    write_json(PATHS["manifest"], manifest)


def main():
    seed = CONFIG["seed"]
    settings = CONFIG["proposed"]
    splits = load_splits(("train", "val"))
    schema = read_json(SCHEMA_FILE)
    config = model_config(schema, settings, "A_full")
    print(f"Training {config['architecture']} (variant A_full, seed {seed})", flush=True)
    record = train_model(
        config, splits, seed, LAB4_MODEL,
        log_path=PATHS["experiments"] / "logs" / "lab4_proposed.csv",
    )
    save_background(splits["train"][0], settings["shap_background_rows"], seed)
    counts = np.bincount(splits["train"][1], minlength=len(CLASS_NAMES))
    weights = class_balanced_weights(counts, config["class_balance_beta"])
    record.update({
        "path": record["filename"],
        "filename": LAB4_MODEL.name,
        "config": {key: value for key, value in config.items() if key != "groups"},
        "group_sizes": [len(group) for group in config["groups"]],
        "class_balanced_weights": dict(zip(CLASS_NAMES, weights.round(6).tolist())),
        "training_protocol": {
            key: CONFIG["training"][key]
            for key in ("max_epochs", "learning_rate", "weight_decay", "batch_size",
                        "early_stopping_patience", "scheduler_patience", "scheduler_factor",
                        "cpu_threads")
        },
        "provenance": provenance(),
        "preprocessors": {name: sha256(ARTIFACTS / name) for name in PREPROCESSOR_FILES},
        "environment": environment(),
    })
    if record["preprocessors"]["preprocessor.pkl"] != sha256(PREPROCESSOR_FILE):
        raise RuntimeError("Unexpected preprocessor checksum.")
    update_manifest("proposed_lab4", record)
    print(f"Saved {record['path']} ({record['params']:,} parameters) and updated the manifest.")
    return record


if __name__ == "__main__":
    main()
