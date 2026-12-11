"""Shared paths, dataset labels and artifact verification."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ("Dropout", "Enrolled", "Graduate")
CLASS_MAP = {name: index for index, name in enumerate(CLASS_NAMES)}

with (ROOT / "configs" / "config.yaml").open(encoding="utf-8") as handle:
    CONFIG = yaml.safe_load(handle)

PATHS = {key: ROOT / value for key, value in CONFIG["paths"].items()}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replace_bytes(path, data):
    """Install a file after its entire contents have been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staged = Path(handle.name)
        handle.write(data)
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def write_json(path, data):
    replace_bytes(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
