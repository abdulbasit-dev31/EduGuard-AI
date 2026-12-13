"""Shared fixtures: one in-process app (lifespan runs once) and the demo records."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def client():
    from app.main import app
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def student():
    return json.loads((ROOT / "samples" / "unseen_student.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def demo():
    data = json.loads((ROOT / "samples" / "demo_students.json").read_text(encoding="utf-8"))
    return {s["id"]: s for s in data["students"]}


@pytest.fixture(scope="session")
def dashboard():
    return json.loads((ROOT / "experiments" / "dashboard" / "benchmarks.json").read_text(encoding="utf-8"))
