"""EduGuard AI web app (Lab Terminal, Track A): FastAPI backend + HTML/CSS/JS frontend.

Start it from the project root:

    python app/run.py                                   # opens http://127.0.0.1:8000
    python -m uvicorn app.main:app --port 8000          # same server, no browser

Rules this module follows:
* It imports only src/inference.py from the ML code.
* ONE ModelRegistry is built in lifespan() when the server starts. It loads and
  SHA-256-verifies the five stored models and the shared preprocessor once and
  serves every request with them.
* The engine is PyTorch where it is installed and NumPy elsewhere (the Vercel
  deployment): same files, same predictions (src/inference.py, BACKEND).
* app/ contains no training code and never opens data/.
* Every error reaches the browser as JSON {"error": {...}}, never as a traceback.

Endpoints
    GET  /                 web interface (app/static/)
    GET  /health           status, start-up time, load count, recent requests
    GET  /models           the stored models: parameters, file, SHA-256, parity check
    GET  /schema           form definition: 36 fields in the 8 semantic groups
    GET  /samples          curated held-out students for the demo
    GET  /benchmarks       research dashboard data (experiments/dashboard/benchmarks.json)
    GET  /dataset          the dataset, its 36 features and the checked explanations (experiments/dashboard/dataset.json)
    GET  /audit            code map for the live code audit
    GET  /template.csv     an upload template with one example student
    GET  /stress           stress-test cases (samples/stress_tests/manifest.json); file bytes at /stress/<name>
    POST /predict          one student through one model (+ SHAP, attention, uncertainty)
    POST /compare          the same student through several models
    POST /predict/batch    CSV upload, validated row by row
"""

import json
import logging
import platform
import sys
import threading
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fastapi
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.inference import (
    BACKEND, FORBIDDEN_MODULES, LOW_CONFIDENCE_THRESHOLD, MODEL_ORDER, PROPOSED_KEY, ArtifactError,
    InputValidationError, ModelRegistry, UnknownModelError, code_map, parse_csv_bytes,
)

STATIC = Path(__file__).resolve().parent / "static"
BENCHMARKS = ROOT / "experiments" / "dashboard" / "benchmarks.json"
DATASET = ROOT / "experiments" / "dashboard" / "dataset.json"
DEMO_STUDENTS = ROOT / "samples" / "demo_students.json"
DEFAULT_STUDENT = ROOT / "samples" / "unseen_student.json"
STRESS_DIR = ROOT / "samples" / "stress_tests"
MAX_JSON_BYTES = 256 * 1024
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
UPLOAD_SUFFIXES = {".csv", ".txt"}
MODEL_LOCK = threading.Lock()   # one inference at a time: SHAP and the explanation cache are not thread-safe

log = logging.getLogger("eduguard")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%H:%M:%S"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)


def module_version(name):
    """__version__ of an imported module, written as the offline run recorded it (e.g. 2.7.1+cpu)."""
    module = sys.modules.get(name)
    return None if module is None else getattr(module, "__version__", None)


def error_body(status, code, message, issues=None, hint=None, **extra):
    body = {"status": status, "code": code, "message": message}
    if issues:
        body["issues"] = issues
    if hint:
        body["hint"] = hint
    body.update(extra)
    return JSONResponse(status_code=status, content={"error": body})


@asynccontextmanager
async def lifespan(app):
    state = app.state
    state.started_at = time.time()
    state.load_count = 0
    state.registry, state.load_error = None, None
    state.requests = deque(maxlen=80)
    state.counters = Counter()
    began = time.perf_counter()
    try:
        state.registry = ModelRegistry()          # the ONLY place stored weights are loaded
        state.load_count += 1
        warm = json.loads(DEFAULT_STUDENT.read_text(encoding="utf-8"))
        # One end-to-end prediction per model before the first request. PyTorch also runs the explanation
        # once to warm its kernels; the NumPy engine has nothing to warm, which keeps a Vercel cold start short.
        for key in state.registry.models:
            state.registry.predict(key, warm, explain=state.registry.backend == "torch", top_k=5)
    except (ArtifactError, OSError, ValueError) as exc:
        state.load_error = str(exc)
        log.error("Models were NOT loaded: %s", exc)
    state.startup_ms = round((time.perf_counter() - began) * 1000, 1)
    state.benchmarks = BENCHMARKS.read_bytes() if BENCHMARKS.is_file() else None
    state.dataset = DATASET.read_bytes() if DATASET.is_file() else None
    state.samples = json.loads(DEMO_STUDENTS.read_text(encoding="utf-8")) if DEMO_STUDENTS.is_file() else None
    if state.registry is not None:
        log.info("EduGuard AI ready: %d models verified and loaded once in %.1f s (registry %.0f ms).",
                 len(state.registry.models), state.startup_ms / 1000, state.registry.load_ms)
    yield


app = FastAPI(
    title="EduGuard AI",
    version="3.0-terminal",
    description="Student outcome early warning: SG-FusionNet vs four Lab 3 baselines, served from stored weights.",
    lifespan=lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=1024)


@app.middleware("http")
async def guard_and_log(request: Request, call_next):
    started = time.perf_counter()
    length = request.headers.get("content-length")
    limit = MAX_UPLOAD_BYTES + 64 * 1024 if request.url.path == "/predict/batch" else MAX_JSON_BYTES
    if request.method == "POST" and length and length.isdigit() and int(length) > limit:
        response = error_body(413, "payload_too_large",
                              f"The request is {int(length) / 1024:.0f} KB; the limit here is {limit // 1024} KB.")
    else:
        response = await call_next(request)
    elapsed = round((time.perf_counter() - started) * 1000, 2)
    response.headers["Server-Timing"] = f"app;dur={elapsed}"
    response.headers["Cache-Control"] = "no-store" if not request.url.path.startswith("/static") else "no-cache"
    path = request.url.path
    if not path.startswith("/static") and path not in ("/favicon.ico", "/health"):
        request.app.state.requests.append({
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "method": request.method, "path": path, "status": response.status_code, "ms": elapsed})
        request.app.state.counters[f"{response.status_code // 100}xx"] += 1
    return response


# ------------------------------------------------------------- error handlers
@app.exception_handler(InputValidationError)
async def invalid_input(request: Request, exc: InputValidationError):
    status = 400 if exc.code in ("empty_file", "no_rows", "bad_csv", "corrupted_file") else 422
    status = 415 if exc.code == "not_csv" else status
    status = 413 if exc.code == "too_many_rows" else status
    return error_body(status, exc.code, exc.message, exc.issues)


@app.exception_handler(UnknownModelError)
async def unknown_model(request: Request, exc: UnknownModelError):
    return error_body(404, "unknown_model", exc.message, available=list(MODEL_ORDER))


@app.exception_handler(RequestValidationError)
async def bad_request(request: Request, exc: RequestValidationError):
    issues = []
    for entry in exc.errors():
        kind = entry.get("type", "")
        where = ".".join(str(part) for part in entry.get("loc", ()) if part != "body")
        if kind == "json_invalid":
            where = ""

            message = "The request body is not valid JSON."
            detail = entry.get("ctx", {}).get("error")
            if detail:
                message += f" ({detail})"
        elif kind == "missing":
            message = f"'{where}' is required." if where else "The request body is required."
        else:
            message = f"'{where}': {entry.get('msg', 'invalid value')}." if where else entry.get("msg", "Invalid request.")
        issues.append({"code": kind or "invalid", "severity": "error", "field": where or None, "message": message})
    summary = issues[0]["message"] if len(issues) == 1 else f"The request has {len(issues)} problems."
    return error_body(422, "bad_request", summary, issues,
                      hint='Send JSON like {"model": "sg_fusionnet", "record": {...36 UCI fields...}}.')


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    messages = {404: f"There is no endpoint at {request.url.path}.",
                405: f"{request.method} is not allowed on {request.url.path}."}
    return error_body(exc.status_code, "http_error", messages.get(exc.status_code, str(exc.detail)))


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    reference = uuid.uuid4().hex[:8]
    log.exception("Unhandled error %s on %s %s", reference, request.method, request.url.path)
    return error_body(500, "internal_error",
                      "The server hit an unexpected problem and logged it. Please try again.",
                      reference=reference)


def one_record(record):
    """The API takes a record only as a JSON object. Strings are refused so a request can never
    make the server open a file path of its choosing."""
    if isinstance(record, dict):
        return record
    kind = {list: "a list", str: "text", int: "a number", float: "a number", bool: "true/false"}.get(type(record), "null")
    raise InputValidationError(
        f"'record' must be a JSON object with the 36 UCI fields; got {kind}.", code="bad_type")


def registry(request: Request):
    reg = request.app.state.registry
    if reg is None:
        raise ServiceUnavailable(request.app.state.load_error)
    return reg


class ServiceUnavailable(Exception):
    pass


@app.exception_handler(ServiceUnavailable)
async def unavailable(request: Request, exc: ServiceUnavailable):
    return error_body(503, "models_unavailable",
                      f"The stored models could not be loaded: {exc}",
                      hint="Restore the files listed in saved_models/weights_manifest.json and restart the server.")


# ----------------------------------------------------------------- requests
class PredictRequest(BaseModel):
    model: str = Field(PROPOSED_KEY, description="One of sg_fusionnet, mlp, resmlp, cnn1d, tabnet")
    record: Any = Field(..., description="The 36 raw UCI fields of one student")
    explain: bool = True
    top_k: int = Field(10, ge=1, le=36)


class CompareRequest(BaseModel):
    models: Optional[list[str]] = Field(None, description="Model keys; default: all five")
    record: Any = Field(..., description="The 36 raw UCI fields of one student")
    explain: bool = False
    top_k: int = Field(6, ge=1, le=36)


# ------------------------------------------------------------------- routes
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html", media_type="text/html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC / "img" / "favicon.svg", media_type="image/svg+xml")


@app.get("/health")
def health(request: Request):
    state = request.app.state
    reg = state.registry
    engine = BACKEND if reg is None else reg.backend
    return {
        "status": "ok" if reg is not None else "degraded",
        "load_error": state.load_error,
        "models_loaded": 0 if reg is None else len(reg.models),
        "load_count": state.load_count,
        "loaded_at": datetime.fromtimestamp(state.started_at, timezone.utc).isoformat(timespec="seconds"),
        "uptime_s": round(time.time() - state.started_at, 1),
        "startup_ms": state.startup_ms,
        "registry_load_ms": None if reg is None else reg.load_ms,
        "checksums_verified": None if reg is None else reg.verify_checksums,
        "engine": engine,
        "torch_threads": reg.threads if reg is not None and engine == "torch" else None,
        "forbidden_modules_imported": [name for name in FORBIDDEN_MODULES if name in sys.modules],
        "benchmarks_available": state.benchmarks is not None,
        "requests": dict(state.counters),
        "recent": list(state.requests)[-25:][::-1],
        "versions": {"python": platform.python_version(), "fastapi": fastapi.__version__,
                     "torch": module_version("torch") if engine == "torch" else None,
                     "numpy": module_version("numpy"), "pandas": module_version("pandas"),
                     "scikit_learn": module_version("sklearn") if engine == "torch" else None},
    }


@app.get("/models")
def models(request: Request):
    reg = registry(request)
    metrics = {}
    if request.app.state.benchmarks:
        for entry in json.loads(request.app.state.benchmarks)["models"]:
            metrics[entry["key"]] = {k: entry["metrics"][k] for k in (
                "accuracy", "macro_f1", "roc_auc_ovr", "pr_auc_ap", "enrolled_recall", "latency_ms")}
    return {
        "proposed": PROPOSED_KEY,
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "loaded_once_at": datetime.fromtimestamp(reg.loaded_at, timezone.utc).isoformat(timespec="seconds"),
        "models": [{**entry, "test_metrics": metrics.get(entry["key"])} for entry in reg.describe()],
        "shared_artifacts": reg.shared.files,
    }


@app.get("/schema")
def schema(request: Request):
    return registry(request).field_schema()


@app.get("/samples")
def samples(request: Request):
    data = request.app.state.samples or {"students": []}
    default = json.loads(DEFAULT_STUDENT.read_text(encoding="utf-8"))
    return {"default": default, **data}


@app.get("/benchmarks")
def benchmarks(request: Request):
    raw = request.app.state.benchmarks
    if raw is None:
        return error_body(503, "benchmarks_missing", "The dashboard data has not been exported yet.",
                          hint="Run: python -m src.export_dashboard")
    return Response(content=raw, media_type="application/json")


@app.get("/dataset")
def dataset(request: Request):
    raw = request.app.state.dataset
    if raw is None:
        return error_body(503, "dataset_missing", "The dataset analysis has not been exported yet.",
                          hint="Run: python -m src.dataset_analysis")
    return Response(content=raw, media_type="application/json")


@app.get("/audit")
def audit(request: Request):
    reg = registry(request)
    return {
        "code_map": code_map(),
        "files": [{"path": entry["weights"], "sha256": entry["sha256"], "verified": entry["verified"],
                   "preprocessing_parity": entry["preprocessing_parity"]} for entry in reg.describe()]
                 + [{"path": f["path"], "sha256": f["sha256"], "verified": f["verified"]}
                    for f in reg.shared.files.values()],
        "forbidden_modules_imported": [name for name in FORBIDDEN_MODULES if name in sys.modules],
        "load_count": request.app.state.load_count,
    }


@app.get("/template.csv", include_in_schema=False)
def template(request: Request):
    reg = registry(request)
    example = json.loads(DEFAULT_STUDENT.read_text(encoding="utf-8"))
    header = ";".join(reg.shared.raw_features)
    row = ";".join(str(example[name]) for name in reg.shared.raw_features)
    return PlainTextResponse(f"{header}\n{row}\n", media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="eduguard_template.csv"'})


@app.get("/stress")
def stress_cases():
    manifest = STRESS_DIR / "manifest.json"
    if not manifest.is_file():
        return error_body(404, "not_found", "No stress-test files yet.", hint="Run: python -m src.make_stress_samples")
    return json.loads(manifest.read_text(encoding="utf-8"))


@app.get("/stress/{name}", include_in_schema=False)
def stress_file(name: str):
    files = {path.name: path for path in STRESS_DIR.glob("*") if path.is_file()} if STRESS_DIR.is_dir() else {}
    if name not in files:
        return error_body(404, "not_found", f"No stress-test file named {name!r}.")
    return FileResponse(files[name], media_type="application/octet-stream")


@app.post("/predict")
def predict(body: PredictRequest, request: Request):
    started = time.perf_counter()
    reg = registry(request)
    with MODEL_LOCK:
        result = reg.predict(body.model, one_record(body.record), explain=body.explain, top_k=body.top_k)
    result["server_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return result


@app.post("/compare")
def compare(body: CompareRequest, request: Request):
    started = time.perf_counter()
    reg = registry(request)
    with MODEL_LOCK:
        result = reg.compare(body.models, one_record(body.record), explain=body.explain, top_k=body.top_k)
    result["server_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return result


@app.post("/predict/batch")
def predict_batch(request: Request, file: Optional[UploadFile] = File(None),
                  models: str = Form(PROPOSED_KEY)):
    reg = registry(request)
    if file is None or not file.filename:
        return error_body(422, "no_file", "Choose a CSV file to upload.")
    name = Path(file.filename).name
    suffix = Path(name).suffix.lower()
    if suffix not in UPLOAD_SUFFIXES:
        shown = suffix or "no extension"
        return error_body(415, "unsupported_file_type",
                          f"{name} is not a CSV file ({shown}). Upload a .csv file with the 36 UCI columns.",
                          hint="In Excel: File > Save As > CSV UTF-8.")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        return error_body(413, "file_too_large",
                          f"{name} is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    keys = [key.strip() for key in models.split(",") if key.strip()] or [PROPOSED_KEY]
    started = time.perf_counter()
    frame, info = parse_csv_bytes(data)
    frame, labels = reg.shared.read(frame)
    with MODEL_LOCK:
        result = reg.predict_table(keys, frame, labels)
    result["file"] = {"name": name, "bytes": len(data), **info}
    result["models"] = keys
    result["server_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return result


@app.get("/class_demo.csv", include_in_schema=False)
def demo_class():
    """The 20 invented students behind the "Check the demo class" button."""
    return FileResponse(ROOT / "samples" / "class_demo_students.csv", media_type="text/csv")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
