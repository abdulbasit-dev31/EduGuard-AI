"""src/numpy_runtime.py (the PyTorch-free engine used on Vercel) against the PyTorch reference.

The deployed web app cannot ship PyTorch, so it runs the same saved files through NumPy.
These tests check that nothing changes for a student: the same checkpoint values, the same
encoded bytes, the same predicted class for every test-split student, and the same SHAP
values up to float32 rounding.
"""

import json
import os
import pickle
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

from src import numpy_runtime as nr
from src.inference import MODEL_ORDER, PROPOSED_KEY, SHAP_STEPS, ModelRegistry
from tests.conftest import ROOT

torch = pytest.importorskip("torch", reason="the parity tests need the PyTorch reference")
pytest.importorskip("sklearn", reason="the parity tests need the scikit-learn reference")

CHECKPOINTS = sorted((ROOT / "saved_models").rglob("*.pt"))


@pytest.fixture(scope="module")
def registries():
    return {"torch": ModelRegistry(backend="torch"), "numpy": ModelRegistry(backend="numpy")}


@pytest.fixture(scope="module")
def test_split(registries, dashboard):
    """The 664 test-split students as the server encodes them."""
    table = dashboard["test_set"]
    shared = registries["torch"].shared
    clean, reports, _ = shared.validate(pd.DataFrame(table["records"], columns=table["fields"]), strict=False)
    assert all(report["valid"] for report in reports)
    return shared.typed(clean), np.array(table["actual"])


def test_model_code_constants_match_pytorch_side():
    from src.baselines.models import BASELINES
    from src.explainability import aggregate_to_raw
    from src.proposed_model import GROUP_SHORT_NAMES, SEMANTIC_GROUPS, encoded_feature_owners

    assert nr.SEMANTIC_GROUPS == SEMANTIC_GROUPS and nr.GROUP_SHORT_NAMES == GROUP_SHORT_NAMES
    assert {k: v[:2] for k, v in nr.BASELINES.items()} == {k: v[:2] for k, v in BASELINES.items()}
    schema = json.loads((ROOT / "saved_models" / "preprocessors" / "feature_schema.json").read_text(encoding="utf-8"))
    owners = encoded_feature_owners(schema)
    assert nr.encoded_feature_owners(schema) == owners
    values = np.random.default_rng(0).normal(size=(2, len(owners), 3))
    assert np.array_equal(nr.aggregate_to_raw(values, owners, schema["raw_features"]),
                          aggregate_to_raw(values, owners, schema["raw_features"]))


@pytest.mark.parametrize("path", CHECKPOINTS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_checkpoint_reader_returns_exactly_what_torch_load_returns(path):
    expected = torch.load(path, map_location="cpu", weights_only=True)
    got, _ = nr.read_checkpoint(path)
    assert list(got) == list(expected)
    for key, value in expected.items():
        if key != "state_dict":
            assert got[key] == value, key
    assert list(got["state_dict"]) == list(expected["state_dict"])
    for name, tensor in expected["state_dict"].items():
        array = got["state_dict"][name]
        assert array.dtype == tensor.numpy().dtype and np.array_equal(array, tensor.numpy()), name


def test_checkpoint_reader_refuses_code(tmp_path):
    """A checkpoint that names any other global (here os.system) is refused, not executed."""
    class Exploit:
        def __reduce__(self):
            return os.system, ("echo pwned",)

    path = tmp_path / "evil.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps({"state_dict": Exploit()}, protocol=2))
    with pytest.raises(pickle.UnpicklingError, match="not allowed"):
        nr.read_checkpoint(path)


def test_preprocessor_reader_refuses_code(tmp_path):
    class Exploit:
        def __reduce__(self):
            return os.system, ("echo pwned",)

    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(Exploit(), protocol=2))
    with pytest.raises(pickle.UnpicklingError, match="not allowed"):
        nr.load_preprocessor(path)


def test_preprocessor_output_is_byte_identical(registries, test_split):
    reference = registries["torch"].shared.preprocessor
    mine = registries["numpy"].shared.preprocessor
    frame, _ = test_split
    assert reference.transform(frame).tobytes() == mine.transform(frame).tobytes()
    # every code 0..250 in every coded field, frequent, rare (infrequent) and never seen
    rows = []
    for name in mine.nominal_columns:
        for code in range(251):
            row = frame.iloc[[0]].copy()
            row[name] = code
            rows.append(row)
    synthetic = pd.concat(rows, ignore_index=True)
    assert reference.transform(synthetic).tobytes() == mine.transform(synthetic).tobytes()
    ref_encoder, my_encoder = (p.named_transformers_["nominal"] for p in (reference, mine))
    assert list(ref_encoder.feature_names_in_) == list(my_encoder.feature_names_in_)
    for a, b in zip(ref_encoder.infrequent_categories_, my_encoder.infrequent_categories_):
        assert (a is None and b is None) or np.array_equal(a, b)


@pytest.mark.parametrize("key", MODEL_ORDER)
def test_same_predictions_on_every_test_student(registries, test_split, key):
    frame, labels = test_split
    encoded = registries["torch"].shared.encode(frame)
    reference = registries["torch"].get(key)
    mine = registries["numpy"].get(key)
    assert mine.params == reference.params
    p_ref, p_mine = reference.forward(encoded), mine.forward(encoded)
    assert np.array_equal(p_ref.argmax(axis=1), p_mine.argmax(axis=1))
    assert np.abs(p_ref - p_mine).max() < 1e-5
    assert np.abs(reference.base_values - mine.base_values).max() < 1e-6
    names = np.array(registries["torch"].shared.class_names)
    assert (names[p_ref.argmax(axis=1)] == labels).mean() == (names[p_mine.argmax(axis=1)] == labels).mean()


@pytest.mark.parametrize("key", MODEL_ORDER)
def test_same_shap_values(registries, test_split, key):
    """Max-pooling (1D-CNN) and sparsemax (TabNet) are piecewise, so a rare path point can land on the
    other side of a kink after float32 rounding; their tolerance is therefore 5e-4 instead of 1e-5."""
    frame, _ = test_split
    encoded = registries["torch"].shared.encode(frame.iloc[[0, 331, 663]])
    reference, mine = registries["torch"].get(key), registries["numpy"].get(key)
    steps = SHAP_STEPS[key]
    expected = reference.engine.attributions(encoded, reference.background, steps)
    got = mine.engine.attributions(encoded, mine.background, steps)
    tolerance = 5e-4 if key in ("cnn1d", "tabnet") else 1e-5
    assert np.abs(expected - got).max() < tolerance


def test_attention_and_gate_match(registries, test_split):
    frame, _ = test_split
    encoded = registries["torch"].shared.encode(frame.iloc[:40])
    expected = registries["torch"].get(PROPOSED_KEY).engine.details(encoded)
    got = registries["numpy"].get(PROPOSED_KEY).engine.details(encoded)
    for a, b in zip(expected["attention"], got["attention"]):
        assert np.abs(a - b).max() < 1e-5
    assert np.abs(expected["rollout"] - got["rollout"]).max() < 1e-5
    assert np.abs(expected["gate"] - got["gate"]).max() < 1e-5


def test_predict_response_is_the_same(registries, demo):
    for student in demo.values():
        record = student["record"]
        for key in MODEL_ORDER:
            a = registries["torch"].predict(key, record, explain=True, top_k=36)
            b = registries["numpy"].predict(key, record, explain=True, top_k=36)
            assert a["prediction"] == b["prediction"] and a["input_fingerprint"] == b["input_fingerprint"]
            for name in a["probabilities"]:
                assert abs(a["probabilities"][name] - b["probabilities"][name]) <= 1e-4
            shap_a = {f["feature"]: f["shap"] for f in a["explanation"]["top_features"]}
            shap_b = {f["feature"]: f["shap"] for f in b["explanation"]["top_features"]}
            assert shap_a.keys() == shap_b.keys()
            assert max(abs(shap_a[name] - shap_b[name]) for name in shap_a) <= 6e-4


def test_numpy_engine_never_imports_pytorch_or_sklearn():
    """What runs on Vercel: a fresh interpreter on the NumPy engine serves a full explained prediction."""
    script = (
        "import json, sys; import src.inference as inf; reg = inf.ModelRegistry(); "
        "s = json.load(open('samples/unseen_student.json')); "
        "r = reg.predict('sg_fusionnet', s, explain=True); "
        "print(json.dumps({'engine': reg.backend, 'prediction': r['prediction'], "
        "'torch': 'torch' in sys.modules, 'sklearn': 'sklearn' in sys.modules}))")
    env = {**os.environ, "EDUGUARD_BACKEND": "numpy"}
    out = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=300)
    assert out.returncode == 0, out.stderr
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result == {"engine": "numpy", "prediction": "Dropout", "torch": False, "sklearn": False}


def test_bad_backend_name_is_refused():
    out = subprocess.run([sys.executable, "-c", "import src.inference"], cwd=ROOT,
                         env={**os.environ, "EDUGUARD_BACKEND": "tensorflow"}, capture_output=True, text=True,
                         timeout=120)
    assert out.returncode != 0 and "EDUGUARD_BACKEND" in out.stderr


def test_health_versions_match_the_offline_run(client, dashboard):
    """/health reports each library the way the benchmark export recorded it (e.g. torch 2.7.1+cpu),
    so screen 08 can say "same as offline run"; the NumPy engine reports None for PyTorch and scikit-learn."""
    health = client.get("/health").json()
    offline = dashboard["environment"]
    for name in ("numpy", "pandas"):
        assert health["versions"][name] == offline[name]
    if health["engine"] == "torch":
        assert health["versions"]["torch"] == offline["torch"]
        assert health["versions"]["scikit_learn"] == offline["scikit_learn"]
    else:
        assert health["versions"]["torch"] is None and health["versions"]["scikit_learn"] is None
