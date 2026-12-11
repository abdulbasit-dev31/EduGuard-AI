"""Write checkpoints and load them with provenance and checksum checks."""

import io

import torch

from src.baselines.models import BASELINES, build_model, count_parameters
from src.common import CLASS_NAMES, PATHS, read_json, replace_bytes, sha256
from src.data_pipeline import PREPROCESSOR_FILE, SPLIT_FILE


def provenance():
    return {
        "raw_csv_sha256": sha256(PATHS["data"]),
        "split_sha256": sha256(SPLIT_FILE),
        "preprocessor_sha256": sha256(PREPROCESSOR_FILE),
    }


def save_checkpoint(path, model, key, input_dim, epoch, score, source):
    data = {
        "state_dict": model.state_dict(),
        "model": key,
        "input_dim": input_dim,
        "classes": list(CLASS_NAMES),
        "best_epoch": epoch,
        "best_val_macro_f1": score,
        "provenance": source,
    }
    stream = io.BytesIO()
    torch.save(data, stream)
    replace_bytes(path, stream.getvalue())


def load_manifest():
    manifest = read_json(PATHS["manifest"])
    if manifest["provenance"] != provenance():
        raise ValueError("The preprocessor, raw data or locked split changed.")
    if set(manifest["models"]) != set(BASELINES):
        raise ValueError("The manifest must describe all four baselines.")
    return manifest


def reload_checkpoint(key, manifest):
    label, filename, _ = BASELINES[key]
    record = manifest["models"][key]
    if record["filename"] != filename:
        raise ValueError(f"Unexpected checkpoint filename for {label}.")
    path = PATHS["weights"] / filename
    if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError(f"Checkpoint size or SHA-256 mismatch for {label}.")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        data["model"] != key
        or data["classes"] != list(CLASS_NAMES)
        or data["provenance"] != manifest["provenance"]
        or data["input_dim"] != manifest["input_dim"]
        or data["best_epoch"] != record["best_val_epoch"]
        or data["best_val_macro_f1"] != record["best_val_macro_f1"]
    ):
        raise ValueError(f"Checkpoint metadata mismatch for {label}.")
    model = build_model(key, data["input_dim"])
    model.load_state_dict(data["state_dict"], strict=True)
    if count_parameters(model) != record["params"]:
        raise ValueError(f"Parameter count mismatch for {label}.")
    return model.eval()
