"""Reload existing weights and repeat the held-out test score without training."""

import math

import numpy as np
import pandas as pd
import torch

from src.baselines.checkpoints import load_manifest, reload_checkpoint
from src.baselines.models import BASELINES, logits_only
from src.common import CLASS_MAP, CLASS_NAMES, PATHS
from src.data_pipeline import SPLIT_FILE, load_splits
from src.common import read_json
from src.metrics import classification_metrics, predict_probabilities


def verify():
    torch.set_num_threads(1)
    manifest = load_manifest()
    features, target = load_splits(("test",))["test"]
    results = pd.read_csv(PATHS["experiments"] / "lab3_baselines_table.csv").set_index("model")
    demonstration = [int(np.flatnonzero(target == code)[0]) for code in CLASS_MAP.values()]
    indices = read_json(SPLIT_FILE)["rows"]["test"]

    for key, (label, filename, _) in BASELINES.items():
        restored = reload_checkpoint(key, manifest)
        scores = predict_probabilities(restored, features, logits_only)
        summary, _, _ = classification_metrics(target, scores)
        if not math.isclose(summary["macro_f1"], results.loc[label, "macro_f1"], abs_tol=0.002):
            raise ValueError(f"{label} test Macro-F1 disagrees with the benchmark CSV.")
        record = manifest["models"][key]
        print(f"OK | {label} | {filename} | epoch {record['best_val_epoch']} | test Macro-F1 {summary['macro_f1']:.4f}")
        for position in demonstration:
            probabilities = scores[position]
            predicted = int(probabilities.argmax())
            print(f"  Row {indices[position]} | actual {CLASS_NAMES[target[position]]} | prediction {CLASS_NAMES[predicted]} ({probabilities[predicted]:.1%})")
    print("Verified all four models against the saved manifest and held-out benchmark.")


if __name__ == "__main__":
    verify()
