"""The numbers on the pages Overview, The data, The features and Explainable AI.

They are recounted here from the raw CSV with plain Python, without the code that wrote
experiments/dashboard/dataset.json, so a mistake there cannot hide."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CSV_FILE = ROOT / "data" / "raw" / "data.csv"
CLASSES = ["Dropout", "Enrolled", "Graduate"]


@pytest.fixture(scope="module")
def analysis(client):
    response = client.get("/dataset")
    assert response.status_code == 200
    return response.json()


@pytest.fixture(scope="module")
def students():
    with CSV_FILE.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle, delimiter=";"))
    names = [name.strip() for name in rows[0]]
    return [dict(zip(names, row)) for row in rows[1:]]


def outcomes(rows):
    counts = Counter(row["Target"] for row in rows)
    return [counts[c] for c in CLASSES]


def test_dataset_facts_match_the_raw_file(analysis, students):
    facts = analysis["dataset"]
    assert facts["sha256"] == hashlib.sha256(CSV_FILE.read_bytes()).hexdigest()
    assert facts["students"] == len(students) == 4424
    assert facts["features"] == len(students[0]) - 1 == len(analysis["fields"]) == 36
    assert facts["outcomes"] == outcomes(students) == [1421, 794, 2209]
    assert facts["courses"] == len({row["Course"] for row in students})
    assert facts["women"] == sum(row["Gender"] == "0" for row in students)
    assert facts["women"] + facts["men"] == len(students)
    assert facts["from_portugal"] == sum(row["Nacionality"] == "1" for row in students)
    ages = sorted(int(row["Age at enrollment"]) for row in students)
    assert [facts["age"][k] for k in ("youngest", "median", "oldest")] == [ages[0], ages[len(ages) // 2], ages[-1]]


def test_quality_checks_match_the_raw_file(analysis, students):
    quality = analysis["dataset"]["quality"]
    assert quality["missing_cells"] == sum(not cell.strip() for row in students for cell in row.values()) == 0
    assert quality["duplicate_rows"] == len(students) - len({tuple(row.values()) for row in students}) == 0
    for sem in ("1st", "2nd"):
        unit = f"Curricular units {sem} sem"
        assert all(float(r[f"{unit} (approved)"]) <= float(r[f"{unit} (enrolled)"]) for r in students)
        assert all((float(r[f"{unit} (approved)"]) == 0) == (float(r[f"{unit} (grade)"]) == 0) for r in students)
    assert quality["passed_more_than_taken"] == quality["grade_without_pass"] == 0
    empty = [r for r in students if all(float(v) == 0 for k, v in r.items() if k.startswith("Curricular"))]
    assert quality["empty_study_records"] == len(empty)
    assert quality["empty_by_course"] == dict(Counter(r["Course"] for r in empty))


def test_splits_match_the_locked_rows(analysis, students):
    lock = json.loads((ROOT / "saved_models" / "preprocessors" / "split_indices.json").read_text(encoding="utf-8"))["rows"]
    assert analysis["dataset"]["splits"] == {name: outcomes([students[i] for i in rows]) for name, rows in lock.items()}
    assert sorted(i for rows in lock.values() for i in rows) == list(range(len(students)))
    assert analysis["dataset"]["quality"]["students_in_two_splits"] == 0


def test_every_chart_counts_every_student_once(analysis):
    for field in analysis["fields"]:
        parts = field["parts"]
        assert sum(p["n"] for p in parts) == 4424, field["name"]
        assert [sum(p["outcomes"][c] for p in parts) for c in range(3)] == [1421, 794, 2209], field["name"]
        assert all(sum(p["outcomes"]) == p["n"] for p in parts)
        assert len({p["label"] for p in parts}) == len(parts), field["name"]
        assert 0 <= field["link"] <= 1


@pytest.mark.parametrize("name, label, keep", [
    ("Tuition fees up to date", "Fees not paid on time", lambda v: v == 0),
    ("Scholarship holder", "Has a scholarship", lambda v: v == 1),
    ("Debtor", "Owes money", lambda v: v == 1),
    ("Gender", "Women", lambda v: v == 0),
    ("Displaced", "Studies away from home", lambda v: v == 1),
    ("Daytime/evening attendance", "Evening classes", lambda v: v == 0),
    ("International", "From another country", lambda v: v == 1),
    ("Educational special needs", "Has special needs", lambda v: v == 1),
    ("Age at enrollment", "25 to 29 years", lambda v: 25 <= v <= 29),
    ("Age at enrollment", "40 or older", lambda v: v >= 40),
    ("Curricular units 2nd sem (approved)", "Passed nothing", lambda v: v == 0),
    ("Curricular units 2nd sem (approved)", "Passed 7 or more", lambda v: v >= 7),
    ("Curricular units 1st sem (approved)", "Passed 3 or 4", lambda v: v in (3, 4)),
    ("Curricular units 2nd sem (grade)", "11.5 to 12.5", lambda v: 11.5 <= v < 12.5),
    ("Curricular units 2nd sem (evaluations)", "No exams", lambda v: v == 0),
    ("Admission grade", "Below 110", lambda v: v < 110),
    ("Previous qualification (grade)", "130 to 140", lambda v: 130 <= v < 140),
    ("Course", "Nursing", lambda v: v == 9500),
    ("Application mode", "Entry for people over 23", lambda v: v == 39),
    ("Mother's qualification", "Unknown", lambda v: v == 34),
    ("GDP", "Economy shrank", lambda v: v < 0),
])
def test_chart_parts_match_the_raw_file(analysis, students, name, label, keep):
    field = next(f for f in analysis["fields"] if f["name"] == name)
    part = next(p for p in field["parts"] if p["label"] == label)
    assert part["outcomes"] == outcomes([row for row in students if keep(float(row[name]))])


def test_explanations_describe_the_served_model(analysis, dashboard):
    explained = analysis["explanations"]
    ours = next(m for m in dashboard["models"] if m["key"] == "sg_fusionnet")
    assert explained["students"] == dashboard["test_rows"] == sum(explained["answers"]) == 664
    assert explained["agreement"]["macro_f1"] == pytest.approx(ours["metrics"]["macro_f1"], abs=1e-3)
    assert explained["agreement"]["accuracy"] == pytest.approx(ours["metrics"]["accuracy"], abs=1e-3)
    assert sum(g["strongest_for"] for g in explained["groups"]) == pytest.approx(1, abs=1e-3)
    assert sum(explained["base_values"]) == pytest.approx(1, abs=1e-3)


def test_explanations_pass_their_checks(analysis):
    explained = analysis["explanations"]
    assert explained["adds_up"]["largest"] < 0.02
    removed = explained["deletion"]
    assert removed["strongest"] > 2 * removed["random"] > 0 and removed["weakest"] < removed["random"]
    assert explained["stability"]["correlation"] > 0.95
    assert explained["agreement"]["rank_correlation_lab4_gradientshap"] > 0.95
    by_shap = sorted(explained["groups"], key=lambda g: -g["shap"])[:3]
    by_loss = sorted(explained["groups"], key=lambda g: -g["permutation_f1"])[:3]
    assert [g["short"] for g in by_shap] == [g["short"] for g in by_loss] == ["Sem-2", "Sem-1", "Financial"]


def test_live_explanation_uses_the_same_base(client, analysis, student):
    """The page starts every answer from the same average as POST /predict."""
    answer = client.post("/predict", json={"model": "sg_fusionnet", "record": student, "explain": True, "top_k": 36}).json()
    for c, name in enumerate(CLASSES):
        part = answer["explanation"]["per_class"][name]
        assert part["base_value"] == pytest.approx(analysis["explanations"]["base_values"][c], abs=2e-3)
        assert part["base_value"] + sum(part["contributions"].values()) == pytest.approx(part["probability"], abs=0.015)


def test_stored_answers_give_every_confusion_matrix(dashboard):
    """The pages count right and wrong answers with test_set.predicted (unrounded), never with
    the rounded probabilities, which can look tied."""
    test = dashboard["test_set"]
    for model in dashboard["models"]:
        said = test["predicted"][model["key"]]
        matrix = [[0, 0, 0] for _ in CLASSES]
        for truth, answer in zip(test["actual"], said):
            matrix[CLASSES.index(truth)][answer] += 1
        assert matrix == model["confusion"], model["key"]
        assert sum(matrix[c][c] for c in range(3)) == round(model["metrics"]["accuracy"] * len(said))


def test_photos_carry_no_hidden_data():
    """No camera details or location in the photos the app serves."""
    from PIL import Image
    for path in (ROOT / "app" / "static" / "img" / "photos").glob("*.webp"):
        with Image.open(path) as image:
            assert not image.getexif(), path.name
            assert "exif" not in image.info and "xmp" not in image.info, path.name
