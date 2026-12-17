"""Training-free inference engine for EduGuard AI (Lab 4 Task 4 and the Lab Terminal web app).

Run from the project root:

    python src/inference.py                                   # SG-FusionNet, default unseen sample
    python src/inference.py --model resmlp                    # same student through a Lab 3 baseline
    python src/inference.py --model all --no-explain          # all five models on the same input
    python src/inference.py --input samples/unseen_students.csv
    python src/inference.py --input my_student.json --plot experiments/figures/my_student.png

Entry points (all read saved artifacts only):

    ModelPredictor     the proposed SG-FusionNet      saved_models/proposed/best_model.pt
    BaselinePredictor  one Lab 3 baseline             saved_models/baselines/baseline_*_best.pt
    ModelRegistry      all five networks behind ONE shared, verified preprocessor.
                       app/main.py builds exactly one registry when the server starts.

Every file below is checked against the SHA-256 in saved_models/weights_manifest.json,
and every checkpoint must name the same preprocessor SHA-256 it was trained with
(preprocessing parity between training and serving):

    saved_models/preprocessors/preprocessor.pkl       scaler + one-hot encoder fitted on the train split
    saved_models/preprocessors/feature_schema.json    36 raw and 129 encoded columns
    saved_models/preprocessors/class_map.json         Dropout / Enrolled / Graduate
    saved_models/preprocessors/shap_background.npy    SHAP reference rows
    saved_models/preprocessors/input_profile.json     training ranges for input warnings

configs/uci697_codebook.json only supplies human-readable labels. No training
module is imported and data/raw/data.csv is never opened (main() and
tests/test_inference.py assert this).

Two engines run the same files (BACKEND, or EDUGUARD_BACKEND=torch|numpy):

    torch   PyTorch + scikit-learn, the reference used for every reported number
    numpy   src/numpy_runtime.py: NumPy only, for the Vercel deployment where PyTorch does
            not fit. Chosen automatically when PyTorch or scikit-learn is not installed.
            tests/test_numpy_runtime.py checks it against torch on all 664 test students.
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import OrderedDict
from functools import cache
from pathlib import Path
from threading import Lock
from time import perf_counter_ns, time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    # `python src/inference.py` puts src/ first on sys.path. Use the project root instead.
    sys.path[0] = str(ROOT)

import numpy as np
import pandas as pd

from src import numpy_runtime
from src.input_validation import InputValidationError, RecordValidator, load_json, parse_csv_bytes
# Pure NumPy/Python helpers, identical for both engines (the group lists are read from
# src/proposed_model.py itself; tests/test_numpy_runtime.py checks the rest against PyTorch).
from src.numpy_runtime import (
    BASELINES, GROUP_SHORT_NAMES, SEMANTIC_GROUPS, aggregate_to_raw, encoded_feature_owners,
)

__all__ = [
    "BACKEND", "BaselinePredictor", "InputValidationError", "ModelPredictor", "ModelRegistry", "ArtifactError",
    "UnknownModelError", "LOW_CONFIDENCE_THRESHOLD", "PROPOSED_KEY", "MODEL_INFO", "code_map",
    "parse_csv_bytes", "save_explanation_plot",
]

BACKENDS = ("torch", "numpy")


def default_backend():
    """EDUGUARD_BACKEND if set; otherwise torch when PyTorch and scikit-learn are installed, else numpy."""
    wanted = os.environ.get("EDUGUARD_BACKEND", "").strip().lower()
    if wanted:
        if wanted not in BACKENDS:
            raise ValueError(f"EDUGUARD_BACKEND must be one of {BACKENDS}, not {wanted!r}.")
        return wanted
    installed = all(importlib.util.find_spec(name) is not None for name in ("torch", "sklearn"))
    return "torch" if installed else "numpy"


BACKEND = default_backend()

SAVED = ROOT / "saved_models"
PREPROCESSORS = SAVED / "preprocessors"
MANIFEST = SAVED / "weights_manifest.json"
CODEBOOK = ROOT / "configs" / "uci697_codebook.json"
DEFAULT_INPUT = ROOT / "samples" / "unseen_student.json"
PROPOSED_KEY = "sg_fusionnet"

# Below 60% top-class probability a prediction is flagged for human review.
# Chosen on the VALIDATION split in Lab 4 and kept. The final SG-FusionNet flags 28% of the
# students there and is right on 56% of them versus 86% of the rest (test split: 51% versus 86%).
LOW_CONFIDENCE_THRESHOLD = 0.60

# Path points per background row for the live SHAP explanation (src/explainability.py,
# expected_gradients). Chosen so base + sum(SHAP) matches each model's output to about 0.01
# within ~0.3 s; TabNet's sparsemax makes its paths piecewise, so it keeps a larger residual.
SHAP_STEPS = {PROPOSED_KEY: 16, "mlp": 32, "resmlp": 32, "cnn1d": 8, "tabnet": 32}

FORBIDDEN_MODULES = (
    "src.data_pipeline", "src.train_proposed", "src.ablation_study", "src.losses",
    "src.tune_proposed", "src.seed_robustness", "src.evaluate_lab4", "src.export_dashboard",
    "src.self_distillation", "src.crossval_final", "src.dataset_analysis",
    "src.build_input_profile", "src.baselines.train_baselines", "src.baselines.checkpoints",
    "src.baselines.evaluate_baselines",
)

MODEL_INFO = {
    PROPOSED_KEY: {"name": "SG-FusionNet", "role": "proposed", "lab": "Lab 4",
                   "family": "Semantic-group Transformer with gated residual fusion"},
    "mlp": {"name": "MLP", "role": "baseline", "lab": "Lab 3", "family": "Multilayer perceptron"},
    "resmlp": {"name": "Residual MLP", "role": "baseline", "lab": "Lab 3", "family": "Residual MLP"},
    "cnn1d": {"name": "1D-CNN", "role": "baseline", "lab": "Lab 3", "family": "1D convolutional network"},
    "tabnet": {"name": "TabNet", "role": "baseline", "lab": "Lab 3", "family": "Attentive tabular network"},
}
MODEL_ORDER = (PROPOSED_KEY, *BASELINES)


class ArtifactError(RuntimeError):
    """A saved file is missing or does not match weights_manifest.json."""


class UnknownModelError(KeyError):
    def __init__(self, key):
        super().__init__(key)
        self.key = key
        self.message = f"Unknown model {key!r}. Choose one of: {', '.join(MODEL_ORDER)}."


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def relative(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _ms(start, end):
    return round((end - start) / 1e6, 3)


# ================================================================== engines
@cache
def _torch():
    """PyTorch-side modules, imported only when a torch engine is built (never on Vercel)."""
    import joblib
    import torch
    from torch import nn

    from src.baselines.models import build_model, count_parameters, logits_only
    from src.explainability import expected_gradients, expected_probabilities
    from src.proposed_model import attention_rollout, load_proposed_checkpoint

    class LogitsOnly(nn.Module):
        """TabNet returns (logits, mask entropy); SHAP and softmax need logits only."""

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, features):
            return logits_only(self.model(features))

    return SimpleNamespace(
        joblib=joblib, torch=torch, LogitsOnly=LogitsOnly, build_model=build_model,
        count_parameters=count_parameters, expected_gradients=expected_gradients,
        expected_probabilities=expected_probabilities, attention_rollout=attention_rollout,
        load_proposed_checkpoint=load_proposed_checkpoint)


def _set_threads(backend, threads):
    if backend == "torch":
        _torch().torch.set_num_threads(threads)


class _TorchEngine:
    """A PyTorch network behind the small interface the predictors use."""

    def __init__(self, model):
        t = _torch()
        self.model = model.eval()
        self.explainable = t.LogitsOnly(self.model).eval()
        self.params = t.count_parameters(self.model)

    def probabilities(self, encoded):
        t = _torch()
        with t.torch.inference_mode():
            return self.explainable(t.torch.from_numpy(encoded)).softmax(dim=1).numpy()

    def base_values(self, background):
        return _torch().expected_probabilities(self.explainable, background)

    def attributions(self, encoded, background, steps):
        return _torch().expected_gradients(self.explainable, encoded, background, steps=steps)

    def details(self, encoded):
        t = _torch()
        with t.torch.inference_mode():
            _, details = self.model(t.torch.from_numpy(encoded), return_details=True)
        attention = details["attention"]
        return {"attention": [weights.numpy() for weights in attention],
                "rollout": t.attention_rollout(attention).numpy() if attention else None,
                "gate": None if details["gate"] is None else details["gate"].numpy()}

    def warm_up(self, background):
        t = _torch()
        with t.torch.inference_mode():
            for _ in range(5):  # warm up kernels so the first request is not penalised
                self.explainable(t.torch.from_numpy(background[:1]))


class _NumpyEngine:
    """The same network in src/numpy_runtime.py (no PyTorch)."""

    def __init__(self, model):
        self.model = self.explainable = model
        self.params = model.parameter_count()

    def probabilities(self, encoded):
        return self.model.probabilities(encoded)

    def base_values(self, background):
        return numpy_runtime.expected_probabilities(self.model, background)

    def attributions(self, encoded, background, steps):
        return numpy_runtime.expected_gradients(self.model, encoded, background, steps=steps)

    def details(self, encoded):
        details = self.model.details(encoded)
        attention = details["attention"]
        return {"attention": attention,
                "rollout": numpy_runtime.attention_rollout(attention) if attention else None,
                "gate": details["gate"]}

    def warm_up(self, background):
        self.model.probabilities(background[:1])


def _load_proposed(backend, path):
    if backend == "torch":
        model, checkpoint = _torch().load_proposed_checkpoint(path)
        return _TorchEngine(model), checkpoint
    model, checkpoint = numpy_runtime.load_proposed_checkpoint(path)
    return _NumpyEngine(model), checkpoint


def _read_baseline(backend, path):
    """The checkpoint dict, and a function that builds the network from it."""
    if backend == "torch":
        t = _torch()
        data = t.torch.load(path, map_location="cpu", weights_only=True)

        def build(key):
            model = t.build_model(key, data["input_dim"])
            model.load_state_dict(data["state_dict"], strict=True)
            return _TorchEngine(model)
    else:
        data, storage_of = numpy_runtime.read_checkpoint(path)

        def build(key):
            model = numpy_runtime.build_model(key, data["input_dim"], len(data["classes"]))
            return _NumpyEngine(model.load_state_dict(data["state_dict"], strict=True, storage_of=storage_of))
    return data, build


# =================================================================== shared
class SharedArtifacts:
    """Preprocessor, schema and SHAP background shared by all five networks.

    Loaded and SHA-256-verified once. Every model therefore sees exactly the
    encoding that the training pipeline produced (same fitted scaler and encoder).
    """

    def __init__(self, preprocessor_dir=PREPROCESSORS, manifest_path=MANIFEST, verify_checksums=True,
                 backend=None):
        self.backend = backend or BACKEND
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}.")
        self.directory = Path(preprocessor_dir)
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.verify_checksums = verify_checksums
        expected = dict(self.manifest["proposed"]["preprocessors"])
        for name, entry in self.manifest.get("serving", {}).items():
            expected[name] = entry["sha256"]
        self.files = {}
        for name, digest in expected.items():
            path = self.directory / name
            if not path.is_file():
                raise ArtifactError(f"Missing saved file {relative(path)}.")
            if verify_checksums and file_sha256(path) != digest:
                raise ArtifactError(f"{name} does not match the SHA-256 in weights_manifest.json.")
            self.files[name] = {"path": relative(path), "sha256": digest,
                                "bytes": path.stat().st_size, "verified": bool(verify_checksums)}
        self.schema = json.loads((self.directory / "feature_schema.json").read_text(encoding="utf-8"))
        class_map = json.loads((self.directory / "class_map.json").read_text(encoding="utf-8"))
        self.class_names = [name for name, _ in sorted(class_map.items(), key=lambda item: item[1])]
        if self.backend == "torch":
            self.preprocessor = _torch().joblib.load(self.directory / "preprocessor.pkl")
        else:   # the same fitted parameters, read and applied without scikit-learn
            self.preprocessor = numpy_runtime.load_preprocessor(self.directory / "preprocessor.pkl")
        self.preprocessor_sha256 = expected["preprocessor.pkl"]
        self.background = np.load(self.directory / "shap_background.npy").astype(np.float32)
        self.raw_features = list(self.schema["raw_features"])
        self.owners = encoded_feature_owners(self.schema)
        self.profile = load_json(self.directory / "input_profile.json")
        self.codebook = load_json(CODEBOOK) or {}
        self.validator = RecordValidator(self.schema, self.preprocessor, self.profile, self.codebook)
        self.integer_fields = [name for name, rule in self.validator.rules.items() if rule.integer]

    # ------------------------------------------------------------------ input
    def read(self, raw_input):
        """Turn a dict, list, Series, DataFrame or .json/.csv path into a raw frame and labels."""
        if isinstance(raw_input, (str, Path)):
            path = Path(raw_input)
            if path.suffix.lower() == ".csv":
                frame, _ = parse_csv_bytes(path.read_bytes())
                raw_input = frame
            else:
                raw_input = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw_input, dict):
            frame = pd.DataFrame([raw_input], dtype=object)
        elif isinstance(raw_input, list):
            if not all(isinstance(item, dict) for item in raw_input):
                raise InputValidationError("A list input must contain one JSON object per student.",
                                           code="bad_type")
            frame = pd.DataFrame(raw_input, dtype=object)
        elif isinstance(raw_input, pd.Series):
            frame = raw_input.to_frame().T
        elif isinstance(raw_input, pd.DataFrame):
            frame = raw_input.copy()
        else:
            raise InputValidationError("raw_input must be a dict, list, Series, DataFrame or file path.",
                                       code="bad_type")
        label_column = next((c for c in frame.columns if str(c).strip().casefold() == "target"), None)
        labels = frame.pop(label_column).tolist() if label_column is not None else None
        return frame, labels

    def validate(self, frame, strict=True):
        """Validate a raw frame. strict=True raises on the first invalid row."""
        clean, reports, column_warnings = self.validator.validate_frame(frame)
        if strict:
            bad = [report for report in reports if not report["valid"]]
            if bad:
                issues = [entry for report in bad for entry in report["errors"]]
                if len(reports) == 1:
                    for entry in issues:
                        entry.pop("row", None)
                count = len(issues)
                raise InputValidationError(
                    f"{count} value{'s' if count != 1 else ''} need{'s' if count == 1 else ''} fixing "
                    "before prediction.", issues, code="invalid_values")
        return clean, reports, column_warnings

    def typed(self, clean):
        """Restore the integer dtypes of the raw UCI table before encoding."""
        return clean.astype({name: "int64" for name in self.integer_fields})

    def encode(self, clean):
        """Apply the saved, train-fitted preprocessor: 36 raw fields -> 129 encoded columns."""
        return np.ascontiguousarray(self.preprocessor.transform(self.typed(clean)), dtype=np.float32)

    @staticmethod
    def fingerprint(encoded_row):
        """Short hash of the encoded input: identical for every model that receives it."""
        return hashlib.sha256(np.ascontiguousarray(encoded_row, dtype=np.float32).tobytes()).hexdigest()[:16]

    def label(self, field, value):
        """Human-readable meaning of a raw value (codebook labels for codes and yes/no fields)."""
        if field in self.validator.nominal:
            return self.validator.category_label(field, int(value))
        if self.validator.rules[field].kind == "binary":
            labels = self.codebook.get("binary_labels", {})
            return labels.get(field, labels.get("default", {})).get(str(int(value)), "")
        return ""


def uncertainty(probabilities, class_names):
    """Confidence, margin and normalised entropy, plus the low-confidence flag."""
    order = np.argsort(-probabilities)
    top, second = float(probabilities[order[0]]), float(probabilities[order[1]])
    clipped = np.clip(probabilities.astype(np.float64), 1e-12, 1.0)
    entropy = float(-(clipped * np.log(clipped)).sum() / math.log(len(class_names)))
    low = top < LOW_CONFIDENCE_THRESHOLD
    reason = None
    if low:
        reason = (f"Only {top:.0%} for {class_names[order[0]]} (second: {class_names[order[1]]} "
                  f"{second:.0%}). Below the {LOW_CONFIDENCE_THRESHOLD:.0%} threshold, so an advisor "
                  "should review this student before acting.")
    return {"low_confidence": bool(low), "threshold": LOW_CONFIDENCE_THRESHOLD,
            "margin": round(top - second, 4), "entropy": round(entropy, 4),
            "second_choice": class_names[order[1]], "reason": reason}


# ================================================================ networks
class _NetworkPredictor:
    """Prediction and SHAP explanation for one loaded network."""

    key = None

    def _setup(self, engine, shared, weights_path, record, shap_samples, checkpoint_provenance):
        self.shared = shared
        self.engine = engine
        self.model, self.explainable = engine.model, engine.explainable
        self.weights_path = Path(weights_path)
        self.record = record
        self.shap_samples = shap_samples
        self.params = engine.params
        trained_with = (checkpoint_provenance or {}).get("preprocessor_sha256")
        if trained_with and trained_with != shared.preprocessor_sha256:
            raise ArtifactError(
                f"{self.weights_path.name} was trained with a different preprocessor "
                f"({trained_with[:12]}...) than the one being served ({shared.preprocessor_sha256[:12]}...).")
        self.preprocessing_parity = bool(trained_with == shared.preprocessor_sha256)
        self.base_values = engine.base_values(shared.background)
        self._cache, self._lock = OrderedDict(), Lock()
        engine.warm_up(shared.background)

    # Legacy attributes used by Lab 4 scripts and the Colab notebook.
    @property
    def schema(self):
        return self.shared.schema

    @property
    def class_names(self):
        return self.shared.class_names

    @property
    def preprocessor(self):
        return self.shared.preprocessor

    @property
    def raw_features(self):
        return self.shared.raw_features

    @property
    def background(self):
        return self.shared.background

    @property
    def owners(self):
        return self.shared.owners

    @property
    def name(self):
        return MODEL_INFO[self.key]["name"]

    # ------------------------------------------------------------------ input
    def to_frame(self, raw_input):
        """Validated raw frame (floats) and optional labels. Raises InputValidationError."""
        frame, labels = self.shared.read(raw_input)
        clean, _, _ = self.shared.validate(frame, strict=True)
        return clean.reset_index(drop=True), labels

    def encode(self, frame):
        return self.shared.encode(frame)

    # ------------------------------------------------------------- prediction
    def forward(self, encoded):
        """Class probabilities for already-encoded rows."""
        return self.engine.probabilities(encoded)

    def predict_proba(self, raw_input):
        """Class probabilities for one or many raw records (no explanation)."""
        frame, _ = self.to_frame(raw_input)
        return self.forward(self.encode(frame))

    def predict(self, raw_input, explain=True, top_k=8):
        frame, _ = self.shared.read(raw_input)
        clean, reports, column_warnings = self.shared.validate(frame, strict=True)
        if len(clean) != 1:
            raise InputValidationError("predict() expects one student; use predict_many() for several.",
                                       code="too_many_rows")
        clean = clean.reset_index(drop=True)
        started = perf_counter_ns()
        encoded = self.encode(clean)
        encoded_at = perf_counter_ns()
        result = self.predict_encoded(encoded, clean, explain=explain, top_k=top_k,
                                      preprocessing_ms=_ms(started, encoded_at))
        result["warnings"] = column_warnings + [
            {key: value for key, value in entry.items() if key != "row"} for entry in reports[0]["warnings"]]
        return result

    def predict_encoded(self, encoded, frame, explain=True, top_k=8, preprocessing_ms=0.0):
        """Predict one encoded row. `frame` holds the matching raw values for the explanation."""
        started = perf_counter_ns()
        probabilities = self.forward(encoded)[0]
        finished = perf_counter_ns()
        index = int(probabilities.argmax())
        names = self.class_names
        result = {
            "model": self.key,
            "model_name": self.name,
            "role": MODEL_INFO[self.key]["role"],
            "prediction": names[index],
            "confidence": round(float(probabilities[index]), 4),
            "probabilities": {name: round(float(value), 4) for name, value in zip(names, probabilities)},
            "uncertainty": uncertainty(probabilities, names),
            "latency_ms": round(preprocessing_ms + _ms(started, finished), 3),
            "latency_breakdown_ms": {"preprocessing": round(preprocessing_ms, 3),
                                     "model_forward": _ms(started, finished)},
            "input_fingerprint": self.shared.fingerprint(encoded[0]),
        }
        if explain:
            result["explanation"] = self.explain(encoded, frame, index, probabilities, top_k)
        return result

    def predict_many(self, raw_input, explain=False, top_k=8):
        frame, labels = self.to_frame(raw_input)
        results = []
        for position in range(len(frame)):
            row = frame.iloc[[position]].reset_index(drop=True)
            started = perf_counter_ns()
            encoded = self.encode(row)
            result = self.predict_encoded(encoded, row, explain=explain, top_k=top_k,
                                          preprocessing_ms=_ms(started, perf_counter_ns()))
            if labels is not None:
                result["actual"] = labels[position]
            results.append(result)
        return results

    # ---------------------------------------------------------- explanation
    def explain(self, encoded, frame, index, probabilities, top_k=8):
        """Expected Gradients SHAP on P(class) for all classes, summed back to the 36 raw fields."""
        key = (self.shared.fingerprint(encoded[0]), int(top_k))
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            cached = json.loads(json.dumps(cached))
            cached["cached"] = True
            return cached
        started = perf_counter_ns()
        steps = SHAP_STEPS.get(self.key, 16)
        values = self.engine.attributions(encoded, self.background, steps)
        raw = aggregate_to_raw(values, self.owners, self.raw_features)[0]       # [36, classes]
        names, target = self.class_names, self.class_names[index]
        contributions = raw[:, index]
        order = np.argsort(-np.abs(contributions))
        top = [
            {
                "feature": self.raw_features[i],
                "value": float(frame.iloc[0, i]),
                "value_label": self.shared.label(self.raw_features[i], frame.iloc[0, i]),
                "shap": round(float(contributions[i]), 4),
                "effect": f"{'raises' if contributions[i] > 0 else 'lowers'} P({target})",
            }
            for i in order[:top_k]
        ]
        residuals = [float(probabilities[c]) - float(self.base_values[c]) - float(raw[:, c].sum())
                     for c in range(len(names))]
        per_class = {
            name: {
                "base_value": round(float(self.base_values[c]), 4),
                "probability": round(float(probabilities[c]), 4),
                "residual": round(residuals[c], 4),
                "contributions": {self.raw_features[i]: round(float(raw[i, c]), 5)
                                  for i in range(len(self.raw_features))},
            }
            for c, name in enumerate(names)
        }
        base = float(self.base_values[index])
        explanation = {
            "method": (f"Expected Gradients (SHAP) on P(class): {len(self.background)} training rows "
                       f"x {steps} path points; one-hot columns summed per raw field"),
            "background_rows": int(len(self.background)),
            "path_steps": int(steps),
            "target_class": target,
            "base_value": round(base, 4),
            "base_plus_contributions": round(base + float(contributions.sum()), 4),
            "predicted_probability": round(float(probabilities[index]), 4),
            "completeness_residual": round(residuals[index], 4),
            "top_features": top,
            "all_contributions": {self.raw_features[i]: round(float(contributions[i]), 5) for i in order},
            "per_class": per_class,
            "group_attention_rollout": {},
            "attention_branch_gate_mean": None,
        }
        explanation.update(self.extra_explanation(encoded))
        explanation["explanation_ms"] = round((perf_counter_ns() - started) / 1e6, 1)
        with self._lock:
            self._cache[key] = explanation
            while len(self._cache) > 256:
                self._cache.popitem(last=False)
        explanation = json.loads(json.dumps(explanation))
        explanation["cached"] = False
        return explanation

    def extra_explanation(self, encoded):
        return {}

    def describe(self):
        info = MODEL_INFO[self.key]
        return {
            "key": self.key, **info,
            "params": int(self.params),
            "weights": relative(self.weights_path),
            "bytes": self.weights_path.stat().st_size,
            "sha256": self.record["sha256"],
            "verified": bool(self.shared.verify_checksums),
            "preprocessing_parity": self.preprocessing_parity,
            "engine": self.shared.backend,
            "best_val_epoch": self.record.get("best_val_epoch"),
            "best_val_macro_f1": self.record.get("best_val_macro_f1"),
            "explainers": self.explainers,
        }

    explainers = ("Expected Gradients SHAP",)


class ModelPredictor(_NetworkPredictor):
    """The proposed EduGuard SG-FusionNet, loaded from saved weights and preprocessors only."""

    key = PROPOSED_KEY
    explainers = ("Expected Gradients SHAP", "Attention rollout", "Fusion gate")

    def __init__(self, model_dir=SAVED / "proposed", preprocessor_dir=PREPROCESSORS,
                 manifest_path=MANIFEST, verify_checksums=True, shap_samples=200, threads=1, shared=None,
                 backend=None):
        shared = shared or SharedArtifacts(preprocessor_dir, manifest_path, verify_checksums, backend)
        _set_threads(shared.backend, threads)
        weights = Path(model_dir) / "best_model.pt"
        record = shared.manifest["proposed"]
        if not weights.is_file():
            raise ArtifactError(f"Missing saved weights {relative(weights)}.")
        if verify_checksums and file_sha256(weights) != record["sha256"]:
            raise ArtifactError("best_model.pt does not match the SHA-256 in weights_manifest.json.")
        engine, checkpoint = _load_proposed(shared.backend, weights)
        self.config = checkpoint["config"]
        if checkpoint["classes"] != shared.class_names or self.config["input_dim"] != shared.schema["input_dim"]:
            raise ArtifactError("The checkpoint does not match the saved preprocessors.")
        self._setup(engine, shared, weights, record, shap_samples, checkpoint.get("provenance"))
        if self.params != record["params"]:
            raise ArtifactError("Parameter count differs from weights_manifest.json.")

    @property
    def files_read(self):
        return [self.weights_path, self.shared.manifest_path] + [
            self.shared.directory / name for name in self.shared.files] + [CODEBOOK]

    def extra_explanation(self, encoded):
        details = self.engine.details(encoded)
        extra = {}
        if details["attention"]:
            relevance = details["rollout"][0]
            names = self.config["group_names"]
            extra["group_attention_rollout"] = {
                GROUP_SHORT_NAMES.get(name, name): round(float(value), 4)
                for name, value in sorted(zip(names, relevance), key=lambda item: -item[1])}
            extra["groups"] = [
                {"group": name, "short": GROUP_SHORT_NAMES.get(name, name),
                 "fields": SEMANTIC_GROUPS.get(name, []), "relevance": round(float(value), 4)}
                for name, value in zip(names, relevance)]
            extra["attention_maps"] = [
                [[[round(float(v), 4) for v in row] for row in head] for head in layer[0]]
                for layer in details["attention"]]
            extra["attention_tokens"] = ["CLS"] + [GROUP_SHORT_NAMES.get(name, name) for name in names]
        gate = details["gate"]
        if gate is not None:
            values = gate[0]
            extra["attention_branch_gate_mean"] = round(float(values.mean()), 4)
            extra["gate_values"] = [round(float(v), 4) for v in values]
        return extra


class BaselinePredictor(_NetworkPredictor):
    """One Lab 3 baseline restored from saved_models/baselines/ without the training pipeline."""

    def __init__(self, key, shared=None, weights_dir=SAVED / "baselines", verify_checksums=True,
                 shap_samples=200, threads=1, backend=None):
        if key not in BASELINES:
            raise UnknownModelError(key)
        self.key = key
        shared = shared or SharedArtifacts(verify_checksums=verify_checksums, backend=backend)
        _set_threads(shared.backend, threads)
        label, filename, _ = BASELINES[key]
        record = shared.manifest["models"][key]
        path = Path(weights_dir) / filename
        if record["filename"] != filename or not path.is_file():
            raise ArtifactError(f"Missing saved weights for {label}: {relative(path)}.")
        if verify_checksums and (path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]):
            raise ArtifactError(f"Checkpoint size or SHA-256 mismatch for {label}.")
        data, build = _read_baseline(shared.backend, path)
        if (data["model"] != key or data["classes"] != shared.class_names
                or data["input_dim"] != shared.schema["input_dim"]
                or data["best_epoch"] != record["best_val_epoch"]):
            raise ArtifactError(f"Checkpoint metadata mismatch for {label}.")
        self._setup(build(key), shared, path, record, shap_samples, data.get("provenance"))
        if self.params != record["params"]:
            raise ArtifactError(f"Parameter count mismatch for {label}.")


# ================================================================ registry
class ModelRegistry:
    """All five networks loaded ONCE, sharing one verified preprocessor."""

    def __init__(self, verify_checksums=True, shap_samples=200, threads=1, backend=None):
        started = perf_counter_ns()
        self.shared = SharedArtifacts(verify_checksums=verify_checksums, backend=backend)
        self.backend = self.shared.backend
        _set_threads(self.backend, threads)
        self.models = OrderedDict()
        self.models[PROPOSED_KEY] = ModelPredictor(shared=self.shared, verify_checksums=verify_checksums,
                                                   shap_samples=shap_samples, threads=threads)
        for key in BASELINES:
            self.models[key] = BaselinePredictor(key, shared=self.shared, verify_checksums=verify_checksums,
                                                 shap_samples=shap_samples, threads=threads)
        self.load_ms = round((perf_counter_ns() - started) / 1e6, 1)
        self.loaded_at = time()
        self.threads = threads
        self.verify_checksums = verify_checksums

    def get(self, key):
        if key not in self.models:
            raise UnknownModelError(key)
        return self.models[key]

    def describe(self):
        return [model.describe() for model in self.models.values()]

    def prepare(self, record):
        """Validate and encode one raw record once; every model then receives the same tensor."""
        started = perf_counter_ns()
        clean, warnings = self.shared.validator.validate_record(record)
        validated = perf_counter_ns()
        encoded = self.shared.encode(clean)
        encoded_at = perf_counter_ns()
        return {
            "clean": clean, "encoded": encoded, "warnings": warnings,
            "fingerprint": self.shared.fingerprint(encoded[0]),
            "validation_ms": _ms(started, validated), "preprocessing_ms": _ms(validated, encoded_at),
            "record": {name: _plain(clean.iloc[0][name]) for name in self.shared.raw_features},
        }

    def predict(self, key, record, explain=True, top_k=10):
        model = self.get(key)
        prepared = self.prepare(record)
        result = model.predict_encoded(prepared["encoded"], prepared["clean"], explain=explain, top_k=top_k,
                                       preprocessing_ms=prepared["preprocessing_ms"])
        result["latency_breakdown_ms"]["validation"] = prepared["validation_ms"]
        result["warnings"] = prepared["warnings"]
        return result

    def compare(self, keys, record, explain=False, top_k=6):
        """Run the identical encoded input through several models."""
        keys = list(dict.fromkeys(keys or MODEL_ORDER))
        for key in keys:
            self.get(key)
        prepared = self.prepare(record)
        results = [self.models[key].predict_encoded(prepared["encoded"], prepared["clean"], explain=explain,
                                                    top_k=top_k, preprocessing_ms=prepared["preprocessing_ms"])
                   for key in keys]
        votes = {}
        for result in results:
            votes[result["prediction"]] = votes.get(result["prediction"], 0) + 1
        majority = max(votes, key=votes.get)
        return {
            "input": {"fingerprint": prepared["fingerprint"], "warnings": prepared["warnings"],
                      "validation_ms": prepared["validation_ms"],
                      "preprocessing_ms": prepared["preprocessing_ms"], "record": prepared["record"]},
            "results": results,
            "agreement": {"votes": votes, "majority": majority, "unanimous": len(votes) == 1,
                          "same_input_for_all": len({r["input_fingerprint"] for r in results}) == 1},
        }

    def predict_table(self, keys, frame, labels=None):
        """Validate and predict many rows (CSV upload). Invalid rows are reported, not predicted."""
        keys = list(dict.fromkeys(keys or [PROPOSED_KEY]))
        for key in keys:
            self.get(key)
        started = perf_counter_ns()
        clean, reports, column_warnings = self.shared.validate(frame, strict=False)
        validated = perf_counter_ns()
        encoded = self.shared.encode(clean) if len(clean) else np.zeros((0, self.shared.schema["input_dim"]),
                                                                        dtype=np.float32)
        encoded_at = perf_counter_ns()
        probabilities, forward_ms = {}, {}
        for key in keys:
            begin = perf_counter_ns()
            probabilities[key] = self.models[key].forward(encoded) if len(clean) else np.zeros((0, 3))
            forward_ms[key] = _ms(begin, perf_counter_ns())
        names = self.shared.class_names
        position_of = {index: position for position, index in enumerate(clean.index)}
        rows = []
        for index, report in enumerate(reports):
            entry = {"row": report["row"], "valid": report["valid"], "errors": report["errors"],
                     "warnings": report["warnings"]}
            if labels is not None:
                entry["actual"] = None if labels[index] is None else str(labels[index]).strip()
            if report["valid"]:
                position = position_of[index]
                entry["fingerprint"] = self.shared.fingerprint(encoded[position])
                entry["record"] = {name: _plain(clean.loc[index, name]) for name in self.shared.raw_features}
                entry["predictions"] = {}
                for key in keys:
                    p = probabilities[key][position]
                    top = int(p.argmax())
                    entry["predictions"][key] = {
                        "prediction": names[top], "confidence": round(float(p[top]), 4),
                        "probabilities": {name: round(float(v), 4) for name, v in zip(names, p)},
                        "low_confidence": bool(p[top] < LOW_CONFIDENCE_THRESHOLD),
                    }
            rows.append(entry)
        valid = [row for row in rows if row["valid"]]
        summary = {"rows": len(rows), "valid": len(valid), "invalid": len(rows) - len(valid),
                   "with_warnings": sum(bool(row["warnings"]) for row in valid), "models": {}}
        for key in keys:
            counts = {name: 0 for name in names}
            low = 0
            correct = scored = 0
            for row in valid:
                prediction = row["predictions"][key]
                counts[prediction["prediction"]] += 1
                low += prediction["low_confidence"]
                if row.get("actual") in names:
                    scored += 1
                    correct += prediction["prediction"] == row["actual"]
            summary["models"][key] = {
                "counts": counts, "low_confidence": low, "forward_ms": forward_ms[key],
                "accuracy": round(correct / scored, 4) if scored else None, "scored_rows": scored}
        if len(keys) > 1:
            summary["agreement"] = sum(
                len({row["predictions"][k]["prediction"] for k in keys}) == 1 for row in valid)
        return {"rows": rows, "summary": summary, "column_warnings": column_warnings,
                "timing_ms": {"validation": _ms(started, validated), "preprocessing": _ms(validated, encoded_at),
                              "models": forward_ms}}

    def field_schema(self):
        """Everything a client needs to build the input form."""
        validator, profile = self.shared.validator, self.shared.profile or {}
        groups = []
        for group, fields in SEMANTIC_GROUPS.items():
            items = []
            for name in fields:
                rule = validator.rules[name]
                meta = self.shared.codebook.get("fields", {}).get(name, {})
                stats = profile.get("fields", {}).get(name, {})
                item = {"name": name, "label": meta.get("label", name), "help": meta.get("help", ""),
                        "unit": meta.get("unit", ""), "kind": rule.kind, "integer": rule.integer,
                        "domain": [rule.low, rule.high], "expected": rule.expected}
                if rule.kind == "nominal":
                    counts = stats.get("counts", {})
                    known = sorted(validator.known_codes[name])
                    item["options"] = [
                        {"code": code, "label": validator.category_label(name, code) or f"Code {code}",
                         "count": counts.get(str(code), 0), "rare": code in validator.rare_codes[name]}
                        for code in known]
                elif rule.kind == "binary":
                    labels = self.shared.codebook.get("binary_labels", {})
                    labels = labels.get(name, labels.get("default", {"0": "No", "1": "Yes"}))
                    item["options"] = [{"code": 0, "label": labels["0"]}, {"code": 1, "label": labels["1"]}]
                    item["share_of_ones"] = stats.get("share_of_ones")
                else:
                    item["training"] = {k: stats.get(k) for k in ("min", "max", "p01", "p99", "median", "mean")}
                    item["histogram"] = stats.get("histogram")
                items.append(item)
            groups.append({"group": group, "short": GROUP_SHORT_NAMES.get(group, group), "fields": items})
        return {
            "raw_features": self.shared.raw_features,
            "classes": self.shared.class_names,
            "groups": groups,
            "macro_contexts": profile.get("macro_contexts", []),
            "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
            "max_rows": 5000,
            "source": self.shared.codebook.get("source", ""),
        }


def _plain(value):
    value = float(value)
    return int(value) if value.is_integer() else value


# ================================================================ code map
CODE_TARGETS = (
    ("Model", "Study-progress step (ratios from the encoded row)", "src/proposed_model.py", "StudyProgress"),
    ("Model", "Semantic group tokenizer", "src/proposed_model.py", "GroupTokenizer"),
    ("Model", "Multi-head self-attention", "src/proposed_model.py", "MultiHeadSelfAttention"),
    ("Model", "Transformer block (pre-LayerNorm)", "src/proposed_model.py", "TransformerBlock"),
    ("Model", "Residual dense branch", "src/proposed_model.py", "ResidualDenseBranch"),
    ("Model", "Gated fusion", "src/proposed_model.py", "GatedFusion"),
    ("Model", "SG-FusionNet forward pass", "src/proposed_model.py", "SGFusionNet.forward"),
    ("Model", "Ablation switches (variants A-E)", "src/proposed_model.py", "VARIANTS"),
    ("Loss", "Class-balanced focal loss", "src/losses.py", "ClassBalancedFocalLoss"),
    ("Loss", "Class-balanced weights (Cui et al.)", "src/losses.py", "class_balanced_weights"),
    ("Training", "Final training loop: averaged weights + early stopping", "src/self_distillation.py", "fit"),
    ("Training", "Teacher networks (each judges students it never saw)", "src/self_distillation.py", "train_teacher"),
    ("Training", "Final network learns from labels and teachers", "src/self_distillation.py", "train_student"),
    ("Training", "Lab 4 training loop (ablation study)", "src/train_proposed.py", "train_model"),
    ("Preprocessing", "Preprocessor fitted on the train split", "src/data_pipeline.py", "prepare"),
    ("Preprocessing", "Same preprocessor applied at inference", "src/inference.py", "SharedArtifacts.encode"),
    ("Preprocessing", "Parity check: checkpoint vs served preprocessor", "src/inference.py",
     "_NetworkPredictor._setup"),
    ("Weights", "SHA-256 check of preprocessors", "src/inference.py", "SharedArtifacts.__init__"),
    ("Weights", "Load proposed checkpoint", "src/proposed_model.py", "load_proposed_checkpoint"),
    ("Weights", "Load + verify a baseline checkpoint", "src/inference.py", "BaselinePredictor.__init__"),
    ("Weights", "All five models loaded once", "src/inference.py", "ModelRegistry.__init__"),
    ("Explainability", "SHAP for each prediction (Expected Gradients, fixed path grid)", "src/explainability.py",
     "expected_gradients"),
    ("Explainability", "Raw-field SHAP: one-hot columns summed per field", "src/numpy_runtime.py", "aggregate_to_raw"),
    ("Explainability", "Attention rollout", "src/proposed_model.py", "attention_rollout"),
    ("Deployment", "Engine choice: PyTorch or NumPy", "src/inference.py", "default_backend"),
    ("Deployment", "Checkpoint reader without PyTorch", "src/numpy_runtime.py", "read_checkpoint"),
    ("Deployment", "Preprocessor without scikit-learn", "src/numpy_runtime.py", "NumpyPreprocessor"),
    ("Deployment", "Input gradients for SHAP without PyTorch", "src/numpy_runtime.py", "Tape"),
    ("Validation", "Field rules (hard errors)", "src/input_validation.py", "field_rules"),
    ("Validation", "Training-range and consistency warnings", "src/input_validation.py",
     "RecordValidator.check_values"),
    ("Validation", "CSV upload parsing", "src/input_validation.py", "parse_csv_bytes"),
    ("Web app", "Start-up: registry built once", "app/main.py", "lifespan"),
    ("Web app", "POST /predict", "app/main.py", "predict"),
    ("Web app", "POST /compare", "app/main.py", "compare"),
    ("Web app", "Error handlers (no tracebacks)", "app/main.py", "unhandled_error"),
)


def _find_symbol(tree, dotted):
    parts, nodes = dotted.split("."), tree.body
    found = None
    for part in parts:
        found = None
        for node in nodes:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == part:
                found = node
            elif isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == part for t in node.targets):
                found = node
            if found is not None:
                break
        if found is None:
            return None
        nodes = getattr(found, "body", [])
    return found


def code_map():
    """Where each audited block lives. Found by parsing the source with ast; nothing is imported."""
    entries, trees = [], {}
    for area, topic, file, symbol in CODE_TARGETS:
        path = ROOT / file
        if file not in trees:
            trees[file] = ast.parse(path.read_text(encoding="utf-8")) if path.is_file() else None
        node = _find_symbol(trees[file], symbol) if trees[file] else None
        entries.append({"area": area, "topic": topic, "file": file, "symbol": symbol,
                        "line": getattr(node, "lineno", None),
                        "end_line": getattr(node, "end_lineno", None)})
    return entries


# ==================================================================== plots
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


def _strip(result):
    explanation = result.get("explanation")
    if explanation:
        for key in ("all_contributions", "per_class", "attention_maps", "gate_values", "groups"):
            explanation.pop(key, None)
    return result


def main():
    parser = argparse.ArgumentParser(description="Predict a student outcome from saved weights only.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT),
                        help="JSON object/list or UCI-style CSV with the 36 raw fields")
    parser.add_argument("--model", default=PROPOSED_KEY, choices=(*MODEL_ORDER, "all"),
                        help="which saved model to use (default: the proposed SG-FusionNet)")
    parser.add_argument("--no-explain", action="store_true", help="skip SHAP and attention")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--plot", help="save the SHAP and attention figure for the first record")
    args = parser.parse_args()

    try:
        if args.model == "all":
            registry = ModelRegistry()
            frame, _ = registry.shared.read(args.input)
            record = frame.iloc[0].to_dict()
            output = registry.compare(MODEL_ORDER, record, explain=not args.no_explain, top_k=args.top_k)
            output["results"] = [_strip(result) for result in output["results"]]
            print(json.dumps(output, indent=2))
            files_read = registry.models[PROPOSED_KEY].files_read + [
                m.weights_path for k, m in registry.models.items() if k != PROPOSED_KEY]
        else:
            predictor = (ModelPredictor() if args.model == PROPOSED_KEY else BaselinePredictor(args.model))
            results = predictor.predict_many(args.input, explain=not args.no_explain, top_k=args.top_k)
            results = [_strip(result) for result in results]
            print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
            if args.plot and not args.no_explain:
                print(f"Explanation figure: {save_explanation_plot(results[0], args.plot)}")
            files_read = [predictor.weights_path, predictor.shared.manifest_path] + [
                predictor.shared.directory / name for name in predictor.shared.files] + [CODEBOOK]
    except InputValidationError as error:
        print(json.dumps({"error": error.to_dict()}, indent=2))
        raise SystemExit(2)
    imported = [name for name in FORBIDDEN_MODULES if name in sys.modules]
    if imported:
        raise RuntimeError(f"Inference imported training or dataset code: {imported}")
    files = ", ".join(sorted({relative(path) for path in files_read}))
    print(f"Decoupling check passed: read only {files}. No training or dataset-loading module was imported.")


if __name__ == "__main__":
    main()
