"""Validation-only hyper-parameter check for SG-FusionNet (run before Module 4 training).

Run from the project root:  python -m src.tune_proposed [--workers 4]

Loads ONLY the train and validation splits; the test split is never read.
Each setting is trained with three seeds and ranked by mean validation
Macro-F1, so a choice is not driven by one lucky seed. Checkpoints go to a
temporary folder and are deleted. Output: experiments/lab4_validation_tuning.csv
"""

import argparse
import itertools
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from src.common import CONFIG, PATHS, read_json
from src.data_pipeline import SCHEMA_FILE, load_splits
from src.proposed_model import model_config
from src.train_proposed import train_model


GRID = {
    "token_dim": (32, 64),
    "dropout": (0.10, 0.20),
    "focal_gamma": (1.0, 2.0),
    "class_balance_beta": (0.999, 0.9999),
}
SEEDS = (42, 43, 44)
_SPLITS = None


def run(job):
    global _SPLITS
    overrides, seed, folder = job
    if _SPLITS is None:
        _SPLITS = load_splits(("train", "val"))
    settings = {**CONFIG["proposed"], **overrides}
    settings["attention_dropout"] = settings["dropout"]
    config = model_config(read_json(SCHEMA_FILE), settings, "A_full")
    path = Path(folder) / ("_".join(str(value) for value in overrides.values()) + f"_seed{seed}.pt")
    record = train_model(config, _SPLITS, seed, path, verbose=False)
    return {**overrides, "seed": seed, "params": record["params"],
            "best_val_epoch": record["best_val_epoch"], "val_macro_f1": record["best_val_macro_f1"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    settings = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    with tempfile.TemporaryDirectory() as folder:
        jobs = [(overrides, seed, folder) for overrides in settings for seed in SEEDS]
        print(f"{len(settings)} settings x {len(SEEDS)} seeds = {len(jobs)} validation runs", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            runs = pd.DataFrame(list(pool.map(run, jobs)))
    keys = list(GRID)
    summary = (runs.groupby(keys)["val_macro_f1"].agg(["mean", "std", "min", "max"])
               .reset_index().sort_values("mean", ascending=False))
    summary = summary.rename(columns={c: f"val_macro_f1_{c}" for c in ("mean", "std", "min", "max")})
    summary["params"] = runs.groupby(keys)["params"].first().loc[
        [tuple(row) for row in summary[keys].itertuples(index=False)]].to_numpy()
    summary["selected"] = False
    summary.iloc[0, summary.columns.get_loc("selected")] = True
    summary.to_csv(PATHS["experiments"] / "lab4_validation_tuning.csv", index=False)
    runs.to_csv(PATHS["experiments"] / "logs" / "lab4_validation_tuning_runs.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
