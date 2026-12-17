"""Module 5: controlled ablation study of EduGuard SG-FusionNet.

Run from the project root:  python -m src.ablation_study [--workers 4]

Each variant changes exactly one factor relative to the full model (A):

  (B) w/o multi-head self-attention   primary structural component
  (C) w/o residual dense branch       secondary component (branch + fusion gate)
  (D) w/o class-balanced focal loss   training enhancement -> plain cross-entropy
  (E) w/o semantic feature grouping   tokenizer uses 8 contiguous column chunks

The locked split, saved preprocessor, AdamW settings, batch size, schedule,
early-stopping rule and seed are identical in every run. The required table
uses seed 42. The same five variants are repeated with seeds 42-46 to show
how each delta compares with seed-to-seed noise. This is the Lab 4 study: all
variants, including (A), use the Lab 4 training of src/train_proposed.py. What
the final training adds is measured separately in src/crossval_final.py.

Outputs:
  saved_models/ablations/<variant>_seed<seed>.pt
  experiments/lab4_ablation_table.csv        seed 42 metrics and deltas vs (A)
  experiments/lab4_ablation_multiseed.csv    mean, std and paired deltas over seeds
  experiments/lab4_ablation_runs.csv         every (variant, seed) run
  experiments/figures/lab4_ablation_delta.png
  saved_models/weights_manifest.json         "ablations" entry
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.common import CONFIG, PATHS, read_json, sha256
from src.data_pipeline import SCHEMA_FILE, load_splits
from src.metrics import classification_metrics, latency_ms, predict_probabilities
from src.proposed_model import VARIANTS, load_proposed_checkpoint, model_config
from src.train_proposed import LAB4_MODEL, train_model, update_manifest


PRIMARY_SEED = CONFIG["seed"]
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
           "roc_auc_ovr", "pr_auc_ap")
_SPLITS = None


def identity(output):
    return output


def split_data():
    global _SPLITS
    if _SPLITS is None:
        _SPLITS = load_splits(("train", "val", "test"))
    return _SPLITS


def evaluate(model, splits, with_latency):
    """Validation Macro-F1 plus the full test metric suite from src/metrics.py."""
    val_x, val_y = splits["val"]
    val_summary, _, _ = classification_metrics(val_y, predict_probabilities(model, val_x, identity))
    test_x, test_y = splits["test"]
    summary, per_class, _ = classification_metrics(test_y, predict_probabilities(model, test_x, identity))
    row = {"val_macro_f1": val_summary["macro_f1"], **{name: summary[name] for name in METRICS}}
    for entry in per_class:
        row[f"{entry['class'].lower()}_recall"] = entry["recall"]
        row[f"{entry['class'].lower()}_f1"] = entry["f1"]
    if with_latency:
        row["latency_ms"] = latency_ms(model, splits["test"][0], **CONFIG["benchmark"])
    return row


def saved_record(variant, seed, path, log):
    """Rebuild a run record from an existing checkpoint, its log and the manifest."""
    entry = read_json(PATHS["manifest"])["ablations"]["checkpoints"][f"{variant}_seed{seed}"]
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"{path.name} does not match the SHA-256 in the manifest.")
    history = pd.read_csv(log)
    seconds = float("nan")
    previous = PATHS["experiments"] / "lab4_ablation_runs.csv"
    if previous.is_file():
        runs = pd.read_csv(previous)
        match = runs[(runs["variant"] == variant) & (runs["seed"] == seed)]
        if len(match):
            seconds = float(match["train_seconds"].iloc[0])
    return {**entry, "variant": variant, "seed": seed, "epochs_trained": len(history),
            "train_seconds": seconds}


def run_job(job):
    variant, seed, from_saved = job
    splits = split_data()
    schema = read_json(SCHEMA_FILE)
    config = model_config(schema, CONFIG["proposed"], variant)
    path = PATHS["ablations"] / f"{variant}_seed{seed}.pt"
    log = PATHS["experiments"] / "logs" / "ablations" / f"{variant}_seed{seed}.csv"
    if from_saved:
        record = saved_record(variant, seed, path, log)
    else:
        record = train_model(config, splits, seed, path, log_path=log)
    model, _ = load_proposed_checkpoint(path)
    spec = VARIANTS[variant]
    row = {
        "variant": variant, "label": spec["label"], "removed": spec["removed"], "seed": seed,
        "params": record["params"], "best_val_epoch": record["best_val_epoch"],
        "epochs_trained": record["epochs_trained"], "train_seconds": record["train_seconds"],
        **evaluate(model, splits, with_latency=seed == PRIMARY_SEED),
    }
    return row, record


def same_weights(path_a, path_b):
    first = torch.load(path_a, map_location="cpu", weights_only=True)["state_dict"]
    second = torch.load(path_b, map_location="cpu", weights_only=True)["state_dict"]
    return first.keys() == second.keys() and all(torch.equal(first[k], second[k]) for k in first)


def delta_plot(primary, summary, path):
    order = [key for key in VARIANTS if key != "A_full"]
    labels = [VARIANTS[key]["label"].replace("(", "").replace(")", "", 1) for key in order]
    panels = (
        ("macro_f1", "Δ test Macro-F1"),
        ("enrolled_recall", "Δ test Enrolled recall"),
        ("dropout_recall", "Δ test Dropout recall"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.3), sharey=True, layout="constrained")
    y = np.arange(len(order))
    for axis, (metric, title) in zip(axes, panels):
        single = [primary.loc[key, f"delta_{metric}"] for key in order]
        mean = [summary.loc[key, f"delta_{metric}_mean"] for key in order]
        spread = [summary.loc[key, f"delta_{metric}_std"] for key in order]
        axis.barh(y, single, color=["#B4443C" if v < 0 else "#2F855A" for v in single],
                  alpha=0.85, label="Seed 42 (table)")
        axis.errorbar(mean, y, xerr=spread, fmt="o", color="#172C42", ms=4, capsize=3,
                      label="5-seed mean ± std")
        axis.axvline(0, color="#4B5563", lw=0.9)
        axis.set_title(title, fontsize=10)
        axis.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(y, labels, fontsize=8)
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, fontsize=8, loc="outside lower center", ncol=2)
    fig.suptitle("Ablation: change relative to the full SG-FusionNet (A); negative = component helps",
                 fontsize=10.5)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=CONFIG["proposed"]["ablation_seeds"])
    parser.add_argument("--from-saved", action="store_true",
                        help="re-evaluate the saved ablation checkpoints instead of retraining")
    args = parser.parse_args()
    if PRIMARY_SEED not in args.seeds:
        raise ValueError(f"The seed list must include the primary seed {PRIMARY_SEED}.")
    jobs = [(variant, seed, args.from_saved) for seed in args.seeds for variant in VARIANTS]
    action = "evaluations of saved checkpoints" if args.from_saved else "ablation trainings"
    print(f"Running {len(jobs)} {action} with {args.workers} worker(s)", flush=True)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            outputs = list(pool.map(run_job, jobs))
    else:
        outputs = [run_job(job) for job in jobs]

    runs = pd.DataFrame([row for row, _ in outputs])
    experiments = PATHS["experiments"]
    runs.to_csv(experiments / "lab4_ablation_runs.csv", index=False)

    tracked = ("macro_f1", "accuracy", "roc_auc_ovr", "pr_auc_ap", "enrolled_f1",
               "enrolled_recall", "dropout_recall", "val_macro_f1")
    primary = runs[runs["seed"] == PRIMARY_SEED].set_index("variant").loc[list(VARIANTS)]
    for metric in tracked:
        primary[f"delta_{metric}"] = primary[metric] - primary.loc["A_full", metric]
    primary.reset_index().drop(columns=["seed"]).to_csv(experiments / "lab4_ablation_table.csv", index=False)

    reference = runs[runs["variant"] == "A_full"].set_index("seed")
    summary_rows = []
    for variant in VARIANTS:
        subset = runs[runs["variant"] == variant].set_index("seed").loc[reference.index]
        entry = {"variant": variant, "label": VARIANTS[variant]["label"], "seeds": len(subset)}
        for metric in tracked:
            delta = subset[metric] - reference[metric]
            entry[f"{metric}_mean"] = subset[metric].mean()
            entry[f"{metric}_std"] = subset[metric].std(ddof=1)
            entry[f"delta_{metric}_mean"] = delta.mean()
            entry[f"delta_{metric}_std"] = delta.std(ddof=1)
            entry[f"seeds_below_A_{metric}"] = int((delta < 0).sum())
        summary_rows.append(entry)
    summary = pd.DataFrame(summary_rows).set_index("variant")
    summary.reset_index().to_csv(experiments / "lab4_ablation_multiseed.csv", index=False)

    figures = experiments / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    delta_plot(primary, summary, figures / "lab4_ablation_delta.png")

    reproduced = same_weights(PATHS["ablations"] / f"A_full_seed{PRIMARY_SEED}.pt", LAB4_MODEL)
    update_manifest("ablations", {
        "primary_seed": PRIMARY_SEED,
        "seeds": args.seeds,
        "full_model_reproduces_lab4_model": reproduced,
        "checkpoints": {
            f"{record['variant']}_seed{record['seed']}": {
                key: record[key] for key in (
                    "filename", "params", "bytes", "best_val_epoch", "best_val_macro_f1",
                    "epochs_trained", "sha256")
            }
            for _, record in outputs
        },
    })
    columns = ["label", "params", "val_macro_f1", "macro_f1", "delta_macro_f1",
               "enrolled_f1", "delta_enrolled_f1", "roc_auc_ovr"]
    print(primary[columns].round(4).to_string())
    print(summary[["macro_f1_mean", "macro_f1_std", "delta_macro_f1_mean", "delta_macro_f1_std"]]
          .round(4).to_string())
    print(f"(A) seed {PRIMARY_SEED} reproduces lab4_model.pt bit-for-bit: {reproduced}")


if __name__ == "__main__":
    main()
