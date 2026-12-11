"""Train four baselines and keep each highest-validation-Macro-F1 checkpoint."""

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

from src.baselines.checkpoints import provenance, save_checkpoint
from src.baselines.models import BASELINES, build_model, count_parameters, logits_only
from src.common import CLASS_MAP, CONFIG, PATHS, sha256, write_json
from src.data_pipeline import load_splits


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def tensor_dataset(split):
    features, labels = split
    return TensorDataset(torch.from_numpy(features), torch.from_numpy(labels))


@torch.inference_mode()
def validation_metrics(model, loader, objective):
    model.eval()
    loss_sum = 0.0
    predictions = []
    targets = []
    for features, labels in loader:
        logits = logits_only(model(features))
        loss_sum += objective(logits, labels).item() * len(labels)
        predictions.extend(logits.argmax(dim=1).tolist())
        targets.extend(labels.tolist())
    score = f1_score(
        targets, predictions, labels=list(CLASS_MAP.values()), average="macro", zero_division=0
    )
    return loss_sum / len(targets), float(score)


def train_baselines():
    settings = CONFIG["training"]
    seed = CONFIG["seed"]
    torch.set_num_threads(settings["cpu_threads"])
    splits = load_splits(("train", "val"))
    train = tensor_dataset(splits["train"])
    val = tensor_dataset(splits["val"])
    batch_size = settings["batch_size"]
    if batch_size < 2:
        raise ValueError("Batch normalization requires batches with at least two rows.")
    val_loader = DataLoader(val, batch_size=batch_size)
    input_dim = train.tensors[0].shape[1]
    source = provenance()
    objective = nn.CrossEntropyLoss()
    records = {}
    for key, (label, filename, _) in BASELINES.items():
        set_seed(seed)
        train_loader = DataLoader(
            train, batch_size=batch_size, shuffle=True,
            drop_last=len(train) % batch_size == 1,
            generator=torch.Generator().manual_seed(seed),
        )
        model = build_model(key, input_dim)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=settings["scheduler_factor"],
            patience=settings["scheduler_patience"],
        )
        history = []
        best_score = -1.0
        best_epoch = 0
        started_at = perf_counter()
        path = PATHS["weights"] / filename
        print(f"Training {label}", flush=True)
        for epoch in range(1, settings["max_epochs"] + 1):
            model.train()
            train_ce_sum = 0.0
            seen = 0
            for features, labels in train_loader:
                optimizer.zero_grad(set_to_none=True)
                result = model(features)
                ce = objective(logits_only(result), labels)
                loss = ce
                if key == "tabnet":
                    loss = loss + settings["tabnet_sparsity"] * result[1]
                loss.backward()
                optimizer.step()
                train_ce_sum += ce.item() * len(labels)
                seen += len(labels)
            val_ce, score = validation_metrics(model, val_loader, objective)
            if not np.isfinite([train_ce_sum, val_ce, score]).all():
                raise FloatingPointError(f"Non-finite metrics at epoch {epoch} for {label}.")
            history.append({
                "epoch": epoch, "train_ce": train_ce_sum / seen,
                "val_ce": val_ce, "val_macro_f1": score,
                "learning_rate": optimizer.param_groups[0]["lr"],
            })
            if score > best_score:
                best_score, best_epoch = score, epoch
                save_checkpoint(path, model, key, input_dim, best_epoch, best_score, source)
            scheduler.step(score)
            if epoch - best_epoch >= settings["early_stopping_patience"]:
                break
        size = path.stat().st_size
        records[key] = {
            "model": label,
            "filename": filename,
            "framework": "PyTorch",
            "framework_version": str(torch.__version__),
            "params": count_parameters(model),
            "bytes": size,
            "size_mb": size / 1_000_000,
            "best_val_epoch": best_epoch,
            "best_val_macro_f1": best_score,
            "epochs_trained": len(history),
            "sha256": sha256(path),
        }
        path_log = PATHS["experiments"] / "logs" / f"{key}.csv"
        path_log.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(path_log, index=False)
        elapsed = perf_counter() - started_at
        print(f"  Best epoch {best_epoch} of {len(history)} | validation Macro-F1 {best_score:.4f} | {elapsed:.0f}s", flush=True)

    manifest = {
        "seed": seed,
        "input_dim": input_dim,
        "provenance": source,
        "models": records,
        "training": settings,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": str(torch.__version__),
        },
    }
    write_json(PATHS["manifest"], manifest)
    return manifest


if __name__ == "__main__":
    train_baselines()
