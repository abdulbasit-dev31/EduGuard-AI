# EduGuard AI

**Early warning for university dropout, with a model you can question.** EduGuard AI reads the 36 fields a university already holds about a student (enrolment, background, fees, first-year grades) and estimates whether the student will **drop out**, stay **enrolled** past the normal duration, or **graduate**. It also shows how confident it is and which fields drove the answer.

AIC380 Deep Learning · COMSATS University Islamabad, Attock Campus · release **`v3.0-terminal`** (Lab Terminal). Earlier releases: `v1.0-lab3` (data pipeline and four baselines), `v2.0-lab4` (proposed model, ablation, unified comparison).

![The start page: one question, two buttons, and the three answers the AI can give](docs/screenshots/00_home.png)

## What the web app does

The app is a FastAPI backend plus a plain HTML/CSS/JavaScript frontend (Track A). It loads five trained networks from `saved_models/` once, when the server starts, and never trains anything.

**Two views of every screen.** The *Easy* view is the default: photos and drawings, plain words, one message per page, and one short explanation when you point at anything (on a phone, tap it). Every easy page fits a laptop screen without scrolling. The *Expert* view holds the full evidence: tables, curves, confusion matrices, timings, input fingerprints, code references and raw API JSON. The switch is at the bottom of the menu (key `D`), and the browser remembers it.

| Key | Easy view | Expert view |
| --- | --- | --- |
| `0` | **Home**: what the app is for, and the three answers it can give | (the same page) |
| `1` | **Check a student**: click a face, read the answer and its three main reasons, then try *What if…?* | Predict |
| `2` | **Ask 5 AIs**: five models answer for the same student | Compare models |
| `3` | **Check a class**: give it a CSV file, see who needs help first | Batch CSV |
| `4` | **How good is it?**: 76 of 100 right, and where it fails | Benchmarks |
| `5` | **Parts of the AI**: switch a part off and watch the score | Ablation study |
| `6` | **How it works**: five steps, told with a live student | Architecture & audit |
| `7` | **Try to break it**: 24 broken inputs in one click | Stress test |
| `8` | **Behind the scenes**: the trip of one request, and a speed test | System & API |

| Lab Terminal feature | Where to see it (Expert view names) |
| --- | --- |
| **F1** Raw input with live inference | **01 Predict**: *What if?* sliders for the fields a teacher asks about (units passed, grades, fees, scholarship, debt, age) re-run the model while you drag (about 20 ms without SHAP, full answer with SHAP on release); each slider track is coloured by the answer at every value. *All 36 fields* has the full form in 8 groups. **03 Batch CSV** takes a whole file; the Easy version has a ready demo class of 20 invented students. |
| **F2** Baseline vs proposed on the same input | **01 Predict** runs two models on the same validated record; **02 Compare models** runs all five. Both show that the server encoded the record once (same fingerprint for every model). |
| **F3** Class, probability bars, latency, low-confidence warning, SHAP | Every result card. The warning appears below 0.60 confidence, a threshold chosen on the validation split. SHAP bars sit next to every prediction. |
| **F4** Benchmarks | **04 Benchmarks**: the five-model table, confusion matrices, ROC/PR curves, calibration, training curves, seed robustness, bootstrap tests, model specs. **05 Ablation study**: variants A to E over 5 seeds, the validation-only tuning grid and the error analysis. |
| **F5** Graceful validation | Wrong file types, empty files, missing or duplicate columns, corrupted bytes and impossible values all come back as a clear message in the page. **07 Stress test** runs 24 such cases in one click. |

Two more screens support the viva: **06 Architecture & audit** (interactive tensor diagram of SG-FusionNet that can trace a real student, plus the code and weight audit with file and line numbers) and **08 System & API** (live health, start-up timeline, request log, latency probe, API reference with ready-to-run curl and PowerShell calls).

## Run it

Windows, from the project folder (first run creates `.venv` and installs `requirements-full.txt`; later runs start in about 5 seconds):

```bat
run_app.bat
```

Or by hand, on any OS with Python 3.11 to 3.13:

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-full.txt
python app/run.py                 # opens http://127.0.0.1:8000
python -m pytest                  # 108 tests: API, stress files, inference parity, decoupling, NumPy engine = PyTorch
```

`requirements-full.txt` is everything (PyTorch, training, reports, tests). `requirements.txt` is only what the web app needs; it is the file Vercel installs (see *Live deployment* below).

`python app/run.py --host 0.0.0.0` lets phones on the same Wi-Fi open the demo. If port 8000 is taken, the launcher reuses a running EduGuard server or moves to the next free port.

On the easy pages the class *Enrolled* is called *Still studying* (point at it to see the official name), and the 36 SHAP effects are added up per group of fields, so that three plain reasons are enough.

Keyboard: `0` opens the start page, `1` to `8` switch screens, `D` switches Easy / Expert, `P` toggles big text (for a projector), `?` opens the help, `Ctrl+Enter` re-runs a prediction in the Expert view.

## How it is built

![System architecture](docs/figures/system_architecture.svg)

- **`app/main.py`** builds one `ModelRegistry` in FastAPI's `lifespan()` hook. `/health` reports `load_count = 1` for the life of the process, the SHA-256 check of every weight file, and `forbidden_modules_imported = []`, which proves that no training module (`train_proposed`, `ablation_study`, `losses`, `data_pipeline`, ...) was imported.
- **`src/inference.py`** is the only bridge to the models. All five networks share one fitted preprocessor, so the baseline and the proposed model always see the same 129 encoded columns.
- **`src/input_validation.py`** checks the 36 fields: impossible values are errors (HTTP 422, the field is named), unusual but possible values are warnings (HTTP 200, shown next to the prediction).
- **`src/numpy_runtime.py`** runs the same five networks with NumPy only, for the live deployment where PyTorch does not fit (next section). Locally the server uses PyTorch.
- **`app/static/`** has no framework and no CDN. The easy screens are in `js/easy/` and the expert screens in `js/views/`; both run the same 24 stress tests (`bench.js`) and the same slider rules (`whatif.js`). Every chart and drawing is SVG or CSS written by hand (`js/easy/art.js` draws the student faces and the robots), and the five photos are stored in the app, so the demo works offline. Each explanation is a `data-tip` text that `help.js` shows on hover, keyboard focus or tap.

### Live deployment (Vercel)

The web app is deployed on Vercel as one Python function (`app/main.py`), built from this repository's `main` branch on every push.

**Why there is a second engine.** A Vercel function may be at most 500 MB, and PyTorch alone installs to about 5.4 GB on Linux (the first build stopped with `LAMBDA_SIZE_EXCEEDED`). Inference does not need PyTorch: the five networks are small (36k to 216k parameters), so `src/numpy_runtime.py` runs their forward pass, the Expected Gradients SHAP (with a small reverse-mode gradient tape) and the attention rollout in NumPy. It reads the **same** files: `.pt` checkpoints through a reader that only accepts tensors and plain values, and `preprocessor.pkl` without scikit-learn, after the same SHA-256 checks against `weights_manifest.json`.

**Same answers.** On all 664 test-split students the two engines give the same predicted class for all five models (so the same accuracy), probabilities within 6e-6 and SHAP values within 3e-7 (SG-FusionNet, MLP, Residual MLP) or 1e-4 (1D-CNN and TabNet, whose max-pooling and sparsemax have kinks). Preprocessing is byte-identical and all 30 checkpoints are read value-for-value. `tests/test_numpy_runtime.py` re-checks this on every test run. Every number in the reports was produced with PyTorch.

| File | Purpose |
| --- | --- |
| `requirements.txt` | the six packages the server needs (NumPy, pandas, joblib, FastAPI, Uvicorn, python-multipart); about 95 MB installed |
| `.python-version` | Python 3.13 on Vercel |
| `vercel.json` | leaves data, docs, tests, figures, logs, ablation checkpoints and PDFs out of the function |

The engine is picked when the server starts: PyTorch if PyTorch and scikit-learn are installed, otherwise NumPy; `EDUGUARD_BACKEND=numpy` or `torch` forces one. To try the deployed setup locally: `set EDUGUARD_BACKEND=numpy` (PowerShell: `$env:EDUGUARD_BACKEND="numpy"`), then `python app/run.py`. Screen 08 (Expert) shows which engine answered. Differences on Vercel: the first request after an idle period starts the function (a few seconds; the models load in about 0.6 s), and an uploaded CSV may be at most 4.5 MB.

### The proposed model: SG-FusionNet (52,099 parameters)

![SG-FusionNet tensor diagram](experiments/figures/lab4_architecture.png)

1. **Semantic group tokens.** The 36 raw fields form 8 domain groups (semester 1, semester 2, prior education, finance, demographics, enrolment, family, macro-economy). Each group's encoded columns pass through their own linear layer to a 32-d token.
2. **Group attention.** A learnable CLS token plus 2 pre-LayerNorm Transformer blocks with 4 heads let the groups interact: `[B, 9, 32]`.
3. **Global view.** A residual dense branch reads all 129 columns: 129 → 64 → 64 (residual) → 32.
4. **Gated fusion.** A sigmoid gate mixes the two views per feature: `h = g ⊙ h_attention + (1 − g) ⊙ h_dense`, then a small head gives 3 logits.
5. **Loss.** Class-balanced focal loss (β = 0.999, γ = 1) to lift the minority Enrolled class.

Hyper-parameters were picked on the validation split only (`experiments/lab4_validation_tuning.csv`, 16 configurations). The test split was used once, for the final numbers below.

## Results

All numbers come from the same locked 664-student test split (stratified 70/15/15 split of 4,424 students, seed 42, zero overlap between splits) and the same metric code (`src/metrics.py`).

| Model | Params | Accuracy | Macro-P | Macro-R | Macro-F1 | ROC-AUC | PR-AUC | Enrolled recall | CPU ms / student |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 75,523 | 0.758 | 0.701 | 0.693 | 0.697 | 0.875 | 0.735 | 0.479 | 0.14 |
| Residual MLP | 215,811 | **0.768** | **0.706** | 0.697 | 0.701 | 0.872 | 0.750 | 0.429 | 0.28 |
| 1D-CNN | 48,131 | 0.717 | 0.663 | 0.670 | 0.665 | 0.856 | 0.713 | 0.479 | 0.48 |
| TabNet | 36,008 | 0.730 | 0.665 | 0.620 | 0.623 | 0.832 | 0.680 | 0.218 | 1.61 |
| **SG-FusionNet (ours)** | 52,099 | 0.756 | **0.706** | **0.707** | **0.705** | **0.885** | **0.769** | **0.546** | 1.07 |

What the table does and does not show:

- The single-seed gain over the best baseline is small. A paired bootstrap (2,000 resamples) gives P(ours better) = 0.59 against the Residual MLP and 0.71 against the MLP, so those two differences are within noise. Against the 1D-CNN (0.98) and TabNet (1.00) the gain is clear.
- Retrained with 5 seeds (42 to 46), SG-FusionNet has the best mean Macro-F1 (0.719 ± 0.013, against 0.707 ± 0.012 for the MLP and 0.696 ± 0.016 for the Residual MLP) and the best mean Enrolled recall (0.575). Full table: `experiments/lab4_seed_robustness.csv`.
- Its probabilities are better calibrated than most baselines (expected calibration error 0.066; MLP 0.129, Residual MLP 0.077; TabNet is lower at 0.024 but less accurate).
- The 0.60 low-confidence threshold was chosen on validation. On the test split it flags 20.8 % of students; accuracy is 47.1 % on the flagged ones and 83.1 % on the rest, so the flag means "check this one by hand".
- Its cost: about 1 ms per student on one CPU thread, roughly 8 times the MLP, which is still negligible next to a web request.

### Ablation (5 seeds per variant, change against the full model A)

| Variant | What is removed | Macro-F1 | Seeds below A | Clearest effect |
| --- | --- | ---: | ---: | --- |
| B | multi-head self-attention | −0.013 | 4 of 5 | the largest Macro-F1 and accuracy loss |
| C | residual dense branch + gate | +0.002 | 2 of 5 | Macro-F1 unchanged, but Dropout recall −0.050 (4 of 5 seeds) |
| D | class-balanced focal loss (plain CE) | −0.005 | 4 of 5 | Enrolled recall −0.055 (4 of 5 seeds) |
| E | semantic groups (contiguous chunks instead) | −0.002 | 2 of 5 | Dropout recall −0.024 (4 of 5 seeds) |

Attention is the component that matters most for Macro-F1. The dense branch and the grouping do not raise Macro-F1 on their own; they mainly protect Dropout recall. The seed-42 table required by the lab is `experiments/lab4_ablation_table.csv`; the five failure cases and their root causes are in `experiments/lab4_failure_cases.csv`.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | status, models loaded, `load_count`, checksums, forbidden-module check, request counters |
| GET | `/models` | the five models: parameters, file, SHA-256, verified, preprocessing parity, test metrics |
| GET | `/schema` | the 36 fields: type, allowed values, training range, semantic group |
| GET | `/benchmarks` | every number on the Benchmarks and Ablation screens (built offline by `src/export_dashboard.py`) |
| GET | `/samples` · `/stress` · `/template.csv` | demo students, stress-test files, an empty CSV template (`/class_demo.csv` is the demo class) |
| GET | `/audit` | where each model block, the loss, preprocessing and weight loading live in `src/` (file and line) |
| POST | `/predict` | one model on one record: class, probabilities, confidence flag, latency, SHAP |
| POST | `/compare` | the same record through 2 to 5 models, validated and encoded once |
| POST | `/predict/batch` | a CSV file (`;`, `,` or tab; columns in any order; up to 2 MB and 5,000 rows) |

```bash
curl -s http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d "{\"model\": \"sg_fusionnet\", \"record\": $(cat samples/unseen_student.json)}"
```

Every failure has the same shape, so the page can show it as a message instead of a traceback:

```json
{"error": {"status": 422, "code": "invalid_values",
  "message": "3 values need fixing before this student can be predicted.",
  "issues": [{"field": "Admission grade", "code": "not_a_number", "message": "Admission grade must be a number; got 'abc'."},
             {"field": "Debtor", "code": "not_binary", "message": "Debtor must be 0 or 1; got 3."},
             {"field": "Age at enrollment", "code": "out_of_domain", "message": "Age at enrollment = 120 is impossible; expected a whole number from 15 to 100 years."}]}}
```

## Stress tests

`samples/stress_tests/` holds 15 prepared files for the "unseen stress test" in the viva; `tests/test_api.py` checks each one, and screen 07 runs them live.

| File | Expected answer |
| --- | --- |
| `01_valid_uci_semicolon.csv`, `02_valid_comma_reordered.csv`, `13_excel_eu_decimals.csv` | 200: every row predicted (any separator, any column order, decimal commas) |
| `03_missing_columns.csv` | 422 `missing_fields`, naming the 3 missing columns |
| `04_empty.csv`, `05_header_only.csv` | 400 `empty_file` / `no_rows` |
| `06_corrupted_bytes.csv`, `09_notes.txt` | 400 `corrupted_file` / `bad_csv` |
| `07_photo_renamed.csv`, `08_spreadsheet.xlsx` | 415 `not_csv` / `unsupported_file_type` (with "save as CSV UTF-8" advice) |
| `10_invalid_values.csv` | 200: 1 row predicted, 2 rows rejected with field-level reasons |
| `11_outliers.csv`, `12_unseen_categories.csv` | 200 with warnings (outside the training range, never-seen codes) |
| `14_duplicate_column.csv` | 422 `duplicate_field` |
| `15_too_many_rows.csv` | 413 `too_many_rows` |

## Screens

| | |
| --- | --- |
| ![Check a student](docs/screenshots/01_predict.png) **1. Check a student**: the answer, how sure it is, why, and what really happened | ![Ask 5 AIs](docs/screenshots/02_compare.png) **2. Ask 5 AIs**: a split vote, with how often such a vote was right in the past |
| ![Check a class](docs/screenshots/03_batch.png) **3. Check a class**: the demo class, sorted by who needs help first | ![How good is it?](docs/screenshots/04_benchmarks.png) **4. How good is it?**: the test result as 100 people, next to the four other models |
| ![Parts of the AI](docs/screenshots/05_ablation.png) **5. Parts of the AI**: the model without its attention part | ![How it works](docs/screenshots/06_architecture.png) **6. How it works**: the live mix of the two branches for one student |
| ![Try to break it](docs/screenshots/07_stress.png) **7. Try to break it**: 24 of 24 bad inputs handled | ![Behind the scenes](docs/screenshots/08_system.png) **8. Behind the scenes**: one request followed from the screen to the model and back |

The screenshots show the default *Easy* view at 1440 × 720; press `D` in the app for the *Expert* view.

## Repository map

| Folder | Contents |
| --- | --- |
| `configs/` | `config.yaml` (split, training protocol, SG-FusionNet settings), `uci697_codebook.json` (labels for every coded value) |
| `src/` | data pipeline, baselines, SG-FusionNet, loss, training, tuning, ablation, evaluation, explainability, **inference**, input validation, `numpy_runtime.py` (PyTorch-free engine for the deployment) |
| `saved_models/` | `proposed/best_model.pt`, `baselines/*.pt`, 25 ablation checkpoints, `preprocessors/`, `weights_manifest.json` (bytes, SHA-256, provenance) |
| `experiments/` | every result table (`lab3_*`, `lab4_*`), figures, logs, `dashboard/benchmarks.json` |
| `app/` | `main.py` (FastAPI), `run.py` (launcher), `static/` (HTML, CSS, JavaScript, SVG) |
| `samples/` | `unseen_student.json`, `unseen_students.csv`, `demo_students.json`, `class_demo_students.csv` (20 invented students), `stress_tests/` |
| `tests/` | `test_api.py`, `test_inference.py`, `test_numpy_runtime.py` (NumPy engine against PyTorch) |
| `docs/` | viva guides, release notes, figures, screenshots |
| project root | `Final_Project_Report.pdf` (Lab Terminal), `Lab3_Technical_Report.pdf`, `Lab4_Experiment_Ablation_Report.pdf`, `run_app.bat`, `run_app.ps1`, Colab notebook, `requirements.txt` (web app), `requirements-full.txt` (everything), `vercel.json`, `.python-version` |

## Reproduce from scratch

```bash
python -m src.baselines.verify_weights   # Lab 3: reload the four baselines, reproduce their test scores
python -m src.tune_proposed              # validation-only sweep
python -m src.train_proposed             # SG-FusionNet -> saved_models/proposed/best_model.pt
python -m src.ablation_study             # 5 variants x 5 seeds (--from-saved re-scores the saved weights)
python -m src.seed_robustness            # 5-seed retraining of all models
python -m src.evaluate_lab4              # unified comparison, curves, SHAP, failure audit
python -m src.build_input_profile        # training ranges used for input warnings
python -m src.export_dashboard           # experiments/dashboard/benchmarks.json and the demo students
python -m src.make_stress_samples        # samples/stress_tests/
python src/inference.py --model all      # command-line inference, no web server
```

`EduGuard_AI_Lab4_Colab.ipynb` runs the same steps on Google Colab, including the test suite and a live copy of the web app.

## Limitations

- One public dataset from one Portuguese institution (UCI 697). The model has not been validated on students from another university, and the macro-economic fields only take a handful of values.
- Enrolled is the hard class: recall 0.55 on test. One in five predictions is flagged as low confidence; those need a human look.
- SHAP values explain the model, not the student. They show what the network relies on, which is not the same as what causes dropout.
- The app is a single-process demo server without authentication. It is not meant to hold real student records. The public Vercel copy keeps no data: requests are answered and forgotten.

## Data, licence and authorship

Data: UCI *Predict Students' Dropout and Academic Success* ([doi:10.24432/C5MC89](https://doi.org/10.24432/C5MC89), CC BY 4.0); attribution in `data/README.md`.

Photos: the COMSATS Abbottabad building on the start page is by Majidiqbalwiki (Wikimedia Commons, CC BY-SA 3.0, cropped); the other four are CC0. Sources are listed in `app/static/img/photos/CREDITS.md`. No photo shows a recognisable face, and the student faces are drawn.

Release: tag **`v3.0-terminal`** (see `docs/RELEASE_v3.0-terminal.md`). Each team member commits their own part so that the Git history shows individual authorship.
