"""src/inference.py: weight loading, preprocessing parity, validation and decoupling."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.inference import (
    FORBIDDEN_MODULES, LOW_CONFIDENCE_THRESHOLD, MODEL_ORDER, InputValidationError, ModelPredictor,
    ModelRegistry, code_map,
)
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def registry():
    return ModelRegistry()


def test_registry_loads_and_verifies_all_five_models(registry):
    described = registry.describe()
    assert [m["key"] for m in described] == list(MODEL_ORDER)
    for model in described:
        assert model["verified"] is True, model["key"]
        assert model["preprocessing_parity"] is True, model["key"]
    assert all(f["verified"] for f in registry.shared.files.values())


def test_served_probabilities_match_offline_test_evaluation(registry, dashboard):
    """The web path (raw fields -> validation -> saved preprocessor -> weights) reproduces the
    test-set probabilities computed offline by src/export_dashboard.py."""
    table = dashboard["test_set"]
    frame = pd.DataFrame(table["records"], columns=table["fields"])
    result = registry.predict_table(list(MODEL_ORDER), frame)
    assert result["summary"]["invalid"] == 0
    for key in MODEL_ORDER:
        served = np.array([[row["predictions"][key]["probabilities"][c] for c in dashboard["classes"]]
                           for row in result["rows"]])
        offline = np.array(table["probabilities"][key])
        assert np.abs(served - offline).max() < 2e-3, key


def test_legacy_predictor_api_still_works():
    predictor = ModelPredictor()
    frame = pd.read_csv(ROOT / "samples" / "unseen_students.csv", sep=";")
    probabilities = predictor.predict_proba(frame.drop(columns=["Target"]))
    assert probabilities.shape == (len(frame), 3)
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    result = predictor.predict(ROOT / "samples" / "unseen_student.json", top_k=5)
    assert result["prediction"] == "Dropout"
    assert len(result["explanation"]["top_features"]) == 5


def test_shap_contributions_add_up(registry, student):
    result = registry.predict("sg_fusionnet", student, explain=True, top_k=5)
    for cls, part in result["explanation"]["per_class"].items():
        total = part["base_value"] + sum(part["contributions"].values())
        assert abs(total + part["residual"] - part["probability"]) < 1e-3, cls
        assert abs(part["residual"]) < 0.03, cls      # fixed-grid Expected Gradients adds up


def test_attention_outputs_are_well_formed(registry, student):
    ex = registry.predict("sg_fusionnet", student, explain=True)["explanation"]
    assert len(ex["attention_tokens"]) == 9
    for layer in ex["attention_maps"]:
        assert len(layer) == 4
        rows = np.array(layer).sum(axis=-1)
        assert np.allclose(rows, 1, atol=2e-3)
    assert abs(sum(g["relevance"] for g in ex["groups"]) - 1) < 1e-3
    assert len(ex["gate_values"]) == 32


def test_low_confidence_flag_uses_validation_threshold(registry, demo):
    result = registry.predict("sg_fusionnet", demo["borderline"]["record"], explain=False)
    assert result["uncertainty"]["threshold"] == LOW_CONFIDENCE_THRESHOLD
    assert result["uncertainty"]["low_confidence"] is (result["confidence"] < LOW_CONFIDENCE_THRESHOLD)


@pytest.mark.parametrize("change, code", [
    ({"Age at enrollment": 120}, "out_of_domain"),
    ({"Debtor": 3}, "not_binary"),
    ({"Admission grade": "abc"}, "not_a_number"),
    ({"Curricular units 1st sem (enrolled)": 4.5}, "not_integer"),
    ({"GDP": ""}, "empty_value"),
])
def test_hard_errors_name_the_field(registry, student, change, code):
    record = {**student, **change}
    with pytest.raises(InputValidationError) as info:
        registry.predict("sg_fusionnet", record, explain=False)
    issues = info.value.issues
    assert any(i["code"] == code and i["field"] == next(iter(change)) for i in issues), issues


def test_unusual_values_are_warned_not_refused(registry, student):
    record = {**student, "Age at enrollment": 90, "Course": 1234, "Curricular units 1st sem (approved)": 9}
    result = registry.predict("sg_fusionnet", record, explain=False)
    codes = {w["code"] for w in result["warnings"]}
    assert {"out_of_training_range", "unseen_category", "inconsistent"} <= codes


def test_compare_feeds_identical_input(registry, student):
    result = registry.compare(list(MODEL_ORDER), student)
    assert result["agreement"]["same_input_for_all"] is True
    assert {r["input_fingerprint"] for r in result["results"]} == {result["input"]["fingerprint"]}
    for r in result["results"]:
        alone = registry.predict(r["model"], student, explain=False)
        assert alone["probabilities"] == r["probabilities"]


def test_code_map_points_at_real_definitions():
    for entry in code_map():
        path = ROOT / entry["file"]
        lines = path.read_text(encoding="utf-8").splitlines()
        name = entry["symbol"].split(".")[-1]
        assert name in lines[entry["line"] - 1], entry


def test_inference_imports_no_training_code():
    """A fresh interpreter that loads all five models must not import any training module."""
    script = ("import sys; import src.inference as inf; inf.ModelRegistry(); "
              "print([m for m in inf.FORBIDDEN_MODULES if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]"


def test_cli_runs_all_models_on_a_csv():
    out = subprocess.run([sys.executable, "src/inference.py", "--model", "all", "--no-explain",
                          "--input", "samples/unseen_students.csv"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "Decoupling check" in out.stdout


def test_cli_rejects_bad_input_with_exit_code_2(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("Age at enrollment;Course\n19;9500\n", encoding="utf-8")
    out = subprocess.run([sys.executable, "src/inference.py", "--input", str(bad), "--no-explain"],
                         cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 2
    assert "Traceback" not in out.stdout + out.stderr


def test_forbidden_list_covers_training_entry_points():
    for name in ("src.train_proposed", "src.ablation_study", "src.losses", "src.data_pipeline",
                 "src.self_distillation", "src.crossval_final", "src.dataset_analysis"):
        assert name in FORBIDDEN_MODULES


def test_teachers_only_judge_students_they_never_saw():
    """Self-distillation: a teacher that had seen a student would just repeat the label."""
    pytest.importorskip("torch")
    from src.self_distillation import RECIPE, teacher_jobs

    labels = np.repeat([0, 1, 2], (90, 50, 160))
    judged = np.zeros(len(labels), dtype=int)
    for _, fitted, left_out in teacher_jobs(labels, 42):
        assert not set(fitted) & set(left_out)
        judged[left_out] += 1
    assert (judged == RECIPE["teacher_repeats"]).all()


def test_study_progress_values(registry, student):
    """The ratios inside the network equal the ones worked out by hand from the raw record."""
    torch = pytest.importorskip("torch")
    from src.proposed_model import PROGRESS_FEATURES, StudyProgress, load_proposed_checkpoint

    settings = load_proposed_checkpoint(ROOT / "saved_models" / "proposed" / "best_model.pt")[1]["config"]["progress"]
    record = {**student, "Curricular units 1st sem (enrolled)": 6, "Curricular units 1st sem (approved)": 3,
              "Curricular units 2nd sem (enrolled)": 0, "Curricular units 2nd sem (approved)": 0}
    shared = registry.shared
    encoded = shared.encode(shared.typed(shared.validate(pd.DataFrame([record]), strict=False)[0]))
    values = StudyProgress(settings)(torch.from_numpy(encoded)).numpy()[0, encoded.shape[1]:]
    for value, (name, _, kind, left, right), center, spread in zip(
            values, PROGRESS_FEATURES, settings["center"], settings["spread"]):
        by_hand = record[left] / max(record[right], 1) if kind == "ratio" else record[left] - record[right]
        assert abs(value * spread + center - by_hand) < 1e-3, name
