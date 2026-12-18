"""app/main.py: every endpoint, the load-once rule, and graceful errors (Lab Terminal F1-F5)."""

import ast
import json

import pytest
from fastapi.testclient import TestClient

from tests.conftest import ROOT

CLASSES = ["Dropout", "Enrolled", "Graduate"]
MODELS = ["sg_fusionnet", "mlp", "resmlp", "cnn1d", "tabnet"]


def error(response):
    body = response.json()
    assert "Traceback" not in response.text
    return body["error"]


def test_index_and_static_files(client):
    page = client.get("/")
    assert page.status_code == 200 and "EduGuard" in page.text
    for path in ("/static/js/app.js", "/static/css/app.css", "/static/css/easy.css", "/favicon.ico"):
        assert client.get(path).status_code == 200, path
    for page in ("home", "overview", "data", "architecture", "predict", "compare", "batch", "benchmarks", "ablation",
                 "stress", "features", "explain", "system"):
        assert client.get(f"/static/js/easy/{page}.js").status_code == 200, page
    for path in ("js/easy/home.js", "js/easy/art.js", "js/easy/kit.js"):
        assert client.get(f"/static/{path}").status_code == 200, path
    for photo in ("leaving", "studying", "graduates", "hall", "department"):
        image = client.get(f"/static/img/photos/{photo}.webp")
        assert image.status_code == 200 and image.content[8:12] == b"WEBP", photo


def test_demo_class_is_valid(client):
    """The "Try the demo class" button: 20 invented students, every row can be predicted."""
    demo = client.get("/class_demo.csv")
    assert demo.status_code == 200 and demo.text.startswith("_Student,_Profile,")
    out = client.post("/predict/batch", files={"file": ("class.csv", demo.content, "text/csv")},
                      data={"models": "sg_fusionnet"}).json()
    assert out["summary"]["rows"] == out["summary"]["valid"] == 20
    assert all(row["predictions"]["sg_fusionnet"]["prediction"] for row in out["rows"])


def test_health_reports_models_loaded_once(client):
    for _ in range(3):
        client.post("/predict", json={"record": json.loads((ROOT / "samples/unseen_student.json").read_text())})
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["models_loaded"] == 5
    assert health["load_count"] == 1
    assert health["checksums_verified"] is True
    assert health["forbidden_modules_imported"] == []


def test_models_endpoint(client):
    body = client.get("/models").json()
    assert [m["key"] for m in body["models"]] == MODELS
    assert body["proposed"] == "sg_fusionnet"
    for m in body["models"]:
        assert m["verified"] and m["preprocessing_parity"]
        assert m["test_metrics"]["macro_f1"] > 0.6


def test_predict_returns_class_probabilities_latency_and_shap(client, student):
    r = client.post("/predict", json={"model": "sg_fusionnet", "record": student, "top_k": 6})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in CLASSES
    assert abs(sum(body["probabilities"].values()) - 1) < 2e-3
    assert body["confidence"] == max(body["probabilities"].values())
    assert {"low_confidence", "threshold", "margin"} <= set(body["uncertainty"])
    assert body["latency_ms"] > 0 and body["latency_breakdown_ms"]["model_forward"] > 0
    assert len(body["explanation"]["top_features"]) == 6
    assert set(body["explanation"]["per_class"]) == set(CLASSES)


@pytest.mark.parametrize("model", MODELS)
def test_every_model_predicts_with_an_explanation(client, student, model):
    body = client.post("/predict", json={"model": model, "record": student}).json()
    assert body["model"] == model and body["prediction"] in CLASSES
    assert body["explanation"]["top_features"]


def test_compare_runs_the_exact_same_input(client, student):
    body = client.post("/compare", json={"record": student}).json()
    assert [r["model"] for r in body["results"]] == MODELS
    assert body["agreement"]["same_input_for_all"] is True
    assert {r["input_fingerprint"] for r in body["results"]} == {body["input"]["fingerprint"]}
    single = client.post("/predict", json={"model": "resmlp", "record": student, "explain": False}).json()
    assert single["probabilities"] == body["results"][2]["probabilities"]


@pytest.mark.parametrize("payload, status, code", [
    ({"record": {}}, 422, "empty_input"),
    ({"record": "samples/unseen_student.json"}, 422, "bad_type"),
    ({"record": [1, 2, 3]}, 422, "bad_type"),
    ({"model": "gpt-5", "record": {"Age at enrollment": 19}}, 404, "unknown_model"),
    ({}, 422, "bad_request"),
])
def test_bad_requests_get_clear_messages(client, payload, status, code):
    r = client.post("/predict", json=payload)
    assert r.status_code == status
    assert error(r)["code"] == code


def test_invalid_values_are_reported_per_field(client, student):
    record = {**student, "Age at enrollment": 120, "Debtor": 3, "Admission grade": "abc"}
    r = client.post("/predict", json={"record": record})
    assert r.status_code == 422
    body = error(r)
    assert body["code"] == "invalid_values"
    assert {i["field"] for i in body["issues"]} == {"Age at enrollment", "Debtor", "Admission grade"}


def test_missing_fields_are_listed(client, student):
    record = {k: v for k, v in student.items() if k not in ("GDP", "Course")}
    body = error(client.post("/predict", json={"record": record}))
    assert body["code"] == "missing_fields"
    assert {i["field"] for i in body["issues"]} == {"GDP", "Course"}


def test_malformed_json_body(client):
    r = client.post("/predict", content=b'{"record": {"Age', headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert error(r)["code"] == "bad_request"


def test_oversized_body_is_refused(client, student):
    r = client.post("/predict", json={"record": student, "padding": "x" * 300_000})
    assert r.status_code == 413
    assert error(r)["code"] == "payload_too_large"


def test_unknown_route_and_method(client):
    assert error(client.get("/nope"))["code"] == "http_error"
    assert client.get("/predict").status_code == 405


def test_unexpected_server_error_hides_the_traceback(client, student, monkeypatch):
    from app.main import app
    registry = app.state.registry

    def boom(*args, **kwargs):
        raise RuntimeError("simulated failure deep inside the model")

    monkeypatch.setattr(registry, "predict", boom)
    quiet = TestClient(app, raise_server_exceptions=False)
    r = quiet.post("/predict", json={"record": student})
    assert r.status_code == 500
    body = error(r)
    assert body["code"] == "internal_error" and body["reference"]
    assert "simulated failure" not in r.text


def stress_cases():
    manifest = json.loads((ROOT / "samples/stress_tests/manifest.json").read_text(encoding="utf-8"))
    return manifest["cases"]


@pytest.mark.parametrize("case", stress_cases(), ids=lambda c: c["file"])
def test_stress_files(client, case):
    data = (ROOT / "samples/stress_tests" / case["file"]).read_bytes()
    r = client.post("/predict/batch", files={"file": (case["file"], data, "text/csv")},
                    data={"models": "sg_fusionnet,resmlp"})
    assert r.status_code == case["expect_status"], r.text[:300]
    assert "Traceback" not in r.text
    if case["expect_code"]:
        assert r.json()["error"]["code"] == case["expect_code"]
    else:
        summary = r.json()["summary"]
        expect = case["expect"]
        assert summary["valid"] == expect.get("valid", summary["valid"])
        assert summary["invalid"] == expect.get("invalid", summary["invalid"])
        if expect.get("warnings"):
            assert summary["with_warnings"] > 0


def test_batch_scores_accuracy_when_target_present(client):
    data = (ROOT / "samples/unseen_students.csv").read_bytes()
    body = client.post("/predict/batch", files={"file": ("unseen_students.csv", data, "text/csv")},
                       data={"models": ",".join(MODELS)}).json()
    assert body["summary"]["rows"] == body["summary"]["valid"]
    for key in MODELS:
        assert 0 <= body["summary"]["models"][key]["accuracy"] <= 1


def test_batch_without_file(client):
    r = client.post("/predict/batch", data={"models": "sg_fusionnet"})
    assert r.status_code == 422 and error(r)["code"] == "no_file"


def test_read_only_endpoints(client):
    schema = client.get("/schema").json()
    assert sum(len(g["fields"]) for g in schema["groups"]) == 36
    assert len(client.get("/samples").json()["students"]) >= 5
    bench = client.get("/benchmarks").json()
    assert len(bench["models"]) == 5 and bench["test_rows"] == 664
    audit = client.get("/audit").json()
    assert audit["load_count"] == 1 and audit["forbidden_modules_imported"] == []
    header = client.get("/template.csv").text.splitlines()[0].split(";")
    assert len(header) == 36
    assert client.get("/stress").json()["cases"]


def test_app_package_contains_no_training_code():
    """Lab Terminal rule: zero training code inside app/."""
    banned_calls = {"backward", "step", "zero_grad", "fit"}
    banned_imports = ("torch.optim", "src.train", "src.ablation", "src.losses", "src.data_pipeline", "src.tune")
    for path in (ROOT / "app").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                assert not any(n.startswith(banned_imports) for n in names), (path, names)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in banned_calls, (path, node.func.attr)
    main = (ROOT / "app/main.py").read_text(encoding="utf-8")
    assert "from src.inference import" in main
    assert main.count("ModelRegistry()") == 1
