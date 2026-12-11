"""Standalone, training-free inference for EduGuard SG-FusionNet (Lab 4, Task 4).

Run from the project root:

    python src/inference.py                                   # default unseen sample
    python src/inference.py --input samples/unseen_students.csv
    python src/inference.py --input my_student.json --plot experiments/figures/my_student.png

ModelPredictor reads ONLY these saved artifacts:

    saved_models/proposed/best_model.pt                    weights and architecture config
    saved_models/weights_manifest.json                     SHA-256 checksums
    saved_models/preprocessors/preprocessor.pkl            fitted scaler and one-hot encoder
    saved_models/preprocessors/feature_schema.json         36 raw and 129 encoded columns
    saved_models/preprocessors/class_map.json              Dropout / Enrolled / Graduate
    saved_models/preprocessors/shap_background.npy         SHAP reference rows

It contains no training code and never opens data/raw/data.csv.
predict(raw_input) returns {prediction, confidence, probabilities, latency_ms,
explanation}. The explanation holds GradientSHAP contributions for the 36 raw
fields and attention-rollout relevance for the 8 semantic feature groups.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    # `python src/inference.py` puts src/ first on sys.path. Use the project root instead.
    sys.path[0] = str(ROOT)

import joblib
import numpy as np
import pandas as pd
import torch

from src.explainability import aggregate_to_raw, expected_probabilities, gradient_shap
from src.proposed_model import (
    GROUP_SHORT_NAMES, attention_rollout, encoded_feature_owners, load_proposed_checkpoint,
)


SAVED = ROOT / "saved_models"
DEFAULT_INPUT = ROOT / "samples" / "unseen_student.json"
FORBIDDEN_MODULES = (
    "src.data_pipeline", "src.train_proposed", "src.ablation_study",
    "src.baselines.train_baselines", "src.evaluate_lab4",
)
# The UCI web page spells this header "Nationality"; data.csv uses "Nacionality".
ALIASES = {"Nationality": "Nacionality"}


def file_sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class ModelPredictor:
    """Load saved weights and preprocessors once, then predict raw student records."""

    def __init__(self, model_dir=SAVED / "proposed", preprocessor_dir=SAVED / "preprocessors",
                 manifest_path=SAVED / "weights_manifest.json", verify_checksums=True,
                 shap_samples=200, threads=1):
        model_dir, preprocessor_dir = Path(model_dir), Path(preprocessor_dir)
        weights = model_dir / "best_model.pt"
        self.artifacts = [weights]
        if verify_checksums:
            record = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["proposed"]
            self.artifacts.append(Path(manifest_path))
            if file_sha256(weights) != record["sha256"]:
                raise ValueError("best_model.pt does not match the SHA-256 in weights_manifest.json.")
            for name, digest in record["preprocessors"].items():
                if file_sha256(preprocessor_dir / name) != digest:
                    raise ValueError(f"{name} does not match the SHA-256 in weights_manifest.json.")
        torch.set_num_threads(threads)
        self.schema = json.loads((preprocessor_dir / "feature_schema.json").read_text(encoding="utf-8"))
        class_map = json.loads((preprocessor_dir / "class_map.json").read_text(encoding="utf-8"))
        self.class_names = [name for name, _ in sorted(class_map.items(), key=lambda item: item[1])]
        self.preprocessor = joblib.load(preprocessor_dir / "preprocessor.pkl")
        self.model, checkpoint = load_proposed_checkpoint(weights)
        self.config = checkpoint["config"]
        if checkpoint["classes"] != self.class_names or self.config["input_dim"] != self.schema["input_dim"]:
            raise ValueError("The checkpoint does not match the saved preprocessors.")
        self.background = np.load(preprocessor_dir / "shap_background.npy").astype(np.float32)
        self.artifacts += [preprocessor_dir / name for name in (
            "feature_schema.json", "class_map.json", "preprocessor.pkl", "shap_background.npy")]
        self.raw_features = self.schema["raw_features"]
        self.owners = encoded_feature_owners(self.schema)
        self.shap_samples = shap_samples
        self.base_values = expected_probabilities(self.model, self.background)
        with torch.inference_mode():
            for _ in range(5):  # warm up kernels so the first call is not penalised
                self.model(torch.from_numpy(self.background[:1]))

    # ------------------------------------------------------------------ input
    def to_frame(self, raw_input):
        """Accept a dict, list of dicts, Series, DataFrame, or a .json/.csv path."""
        if isinstance(raw_input, (str, Path)):
            path = Path(raw_input)
            if path.suffix.lower() == ".csv":
                text = path.read_text(encoding="utf-8-sig")
                separator = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
                raw_input = pd.read_csv(path, sep=separator, encoding="utf-8-sig")
            else:
                raw_input = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw_input, dict):
            frame = pd.DataFrame([raw_input])
        elif isinstance(raw_input, list):
            frame = pd.DataFrame(raw_input)
        elif isinstance(raw_input, pd.Series):
            frame = raw_input.to_frame().T
        elif isinstance(raw_input, pd.DataFrame):
            frame = raw_input.copy()
        else:
            raise TypeError("raw_input must be a dict, list, Series, DataFrame or file path.")
        frame.columns = [ALIASES.get(str(name).strip(), str(name).strip()) for name in frame.columns]
        labels = frame.pop("Target").tolist() if "Target" in frame else None
        frame = frame[[name for name in frame.columns if not name.startswith("_")]]
        missing = [name for name in self.raw_features if name not in frame]
        extra = [name for name in frame if name not in self.raw_features]
        if missing or extra:
            raise ValueError(f"Missing raw fields: {missing}. Unexpected fields: {extra}.")
        frame = frame[self.raw_features].apply(pd.to_numeric, errors="raise")
        if frame.empty or not np.isfinite(frame.to_numpy(dtype=np.float64)).all():
            raise ValueError("Every raw field must be a finite number.")
        return frame.reset_index(drop=True), labels

    def encode(self, frame):
        return np.ascontiguousarray(self.preprocessor.transform(frame), dtype=np.float32)

    # ------------------------------------------------------------- prediction
    @torch.inference_mode()
    def predict_proba(self, raw_input):
        """Class probabilities for one or many raw records (no explanation)."""
        frame, _ = self.to_frame(raw_input)
        return self.model(torch.from_numpy(self.encode(frame))).softmax(dim=1).numpy()

    def predict(self, raw_input, explain=True, top_k=8):
        frame, _ = self.to_frame(raw_input)
        if len(frame) != 1:
            raise ValueError("predict() expects one student; use predict_many() for several.")
        started = perf_counter_ns()
        encoded = self.encode(frame)
        encoded_at = perf_counter_ns()
        with torch.inference_mode():
            probabilities = self.model(torch.from_numpy(encoded)).softmax(dim=1)[0].numpy()
        finished = perf_counter_ns()
        index = int(probabilities.argmax())
        result = {
            "prediction": self.class_names[index],
            "confidence": round(float(probabilities[index]), 4),
            "probabilities": {
                name: round(float(value), 4) for name, value in zip(self.class_names, probabilities)
            },
            "latency_ms": round((finished - started) / 1e6, 3),
            "latency_breakdown_ms": {
                "preprocessing": round((encoded_at - started) / 1e6, 3),
                "model_forward": round((finished - encoded_at) / 1e6, 3),
            },
        }
        if explain:
            result["explanation"] = self.explain(encoded, frame, index, probabilities, top_k)
        return result

    def predict_many(self, raw_input, explain=False, top_k=8):
        frame, labels = self.to_frame(raw_input)
        results = []
        for position in range(len(frame)):
            result = self.predict(frame.iloc[[position]], explain=explain, top_k=top_k)
            if labels is not None:
                result["actual"] = labels[position]
            results.append(result)
        return results

    # ---------------------------------------------------------- explanation
    def explain(self, encoded, frame, index, probabilities, top_k=8):
        started = perf_counter_ns()
        values = gradient_shap(self.model, encoded, self.background, nsamples=self.shap_samples, seed=0)
        raw = aggregate_to_raw(values, self.owners, self.raw_features)[0, :, index]
        order = np.argsort(-np.abs(raw))
        target = self.class_names[index]
        top = [
            {
                "feature": self.raw_features[i],
                "value": float(frame.iloc[0, i]),
                "shap": round(float(raw[i]), 4),
                "effect": f"{'raises' if raw[i] > 0 else 'lowers'} P({target})",
            }
            for i in order[:top_k]
        ]
        with torch.inference_mode():
            _, details = self.model(torch.from_numpy(encoded), return_details=True)
        groups = {}
        if details["attention"]:
            relevance = attention_rollout(details["attention"])[0].numpy()
            groups = {
                GROUP_SHORT_NAMES.get(name, name): round(float(value), 4)
                for name, value in sorted(
                    zip(self.config["group_names"], relevance), key=lambda item: -item[1])
            }
        gate = details["gate"]
        base = float(self.base_values[index])
        return {
            "method": "GradientSHAP (expected gradients) on P(class); one-hot columns summed per raw field",
            "target_class": target,
            "base_value": round(base, 4),
            "base_plus_contributions": round(base + float(raw.sum()), 4),
            "predicted_probability": round(float(probabilities[index]), 4),
            "top_features": top,
            "all_contributions": {
                self.raw_features[i]: round(float(raw[i]), 5) for i in order
            },
            "group_attention_rollout": groups,
            "attention_branch_gate_mean": None if gate is None else round(float(gate.mean()), 4),
            "explanation_ms": round((perf_counter_ns() - started) / 1e6, 1),
        }


def save_explanation_plot(result, path, title=None):
    """Horizontal SHAP bars for the top raw fields plus group attention."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    explanation = result["explanation"]
    top = explanation["top_features"][::-1]
    groups = explanation["group_attention_rollout"]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.4, 3.5), width_ratios=(1.65, 1), layout="constrained"
    )
    labels = [f"{item['feature']} = {item['value']:g}" for item in top]
    values = [item["shap"] for item in top]
    left.barh(labels, values, color=["#B4443C" if v > 0 else "#2F6DB5" for v in values])
    left.axvline(0, color="#4B5563", lw=0.8)
    left.set_xlabel(f"SHAP contribution to P({explanation['target_class']})")
    left.tick_params(axis="y", labelsize=8)
    left.set_title(title or (
        f"Prediction {result['prediction']} ({result['confidence']:.1%}) | "
        f"base {explanation['base_value']:.3f}"), fontsize=10)
    left.grid(axis="x", alpha=0.2)
    if groups:
        names = list(groups)[::-1]
        right.barh(names, [groups[name] for name in names], color="#0D6A64")
        right.set_xlabel("Attention-rollout relevance")
        right.set_title("CLS attention over feature groups", fontsize=10)
        right.tick_params(axis="y", labelsize=8)
        right.grid(axis="x", alpha=0.2)
    else:
        right.axis("off")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description="Predict a student outcome from saved weights only.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT),
                        help="JSON object/list or UCI-style CSV with the 36 raw fields")
    parser.add_argument("--no-explain", action="store_true", help="skip SHAP and attention")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--plot", help="save the SHAP and attention figure for the first record")
    args = parser.parse_args()

    predictor = ModelPredictor()
    results = predictor.predict_many(args.input, explain=not args.no_explain, top_k=args.top_k)
    for result in results:
        if "explanation" in result:
            result["explanation"].pop("all_contributions")
    print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
    if args.plot and not args.no_explain:
        print(f"Explanation figure: {save_explanation_plot(results[0], args.plot)}")
    imported = [name for name in FORBIDDEN_MODULES if name in sys.modules]
    if imported:
        raise RuntimeError(f"Inference imported training or dataset code: {imported}")
    files = ", ".join(path.relative_to(ROOT).as_posix() for path in predictor.artifacts)
    print(f"Decoupling check passed: read only {files}. No training or dataset-loading module was imported.")


if __name__ == "__main__":
    main()
