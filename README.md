# EduGuard AI

**Early warning for university dropout, with a model you can question.** EduGuard AI reads the 36 fields a university already holds about a student (enrolment, background, fees, first-year grades) and estimates whether the student will **drop out**, stay **enrolled** past the normal duration, or **graduate**. It also shows how confident it is and which fields drove the answer.

AIC380 Deep Learning · COMSATS University Islamabad, Attock Campus · release **`v3.0-terminal`** (Lab Terminal). Earlier releases: `v1.0-lab3` (data pipeline and four baselines), `v2.0-lab4` (proposed model, ablation, unified comparison).

![The start page: one question, two buttons, and the three answers the AI can give](docs/screenshots/00_home.png)

## What the web app does

The app is a FastAPI backend plus a plain HTML/CSS/JavaScript frontend (Track A). It loads five trained networks from `saved_models/` once, when the server starts, and never trains anything.

**Two views of every screen.** The *Easy* view is the default: photos and drawings, plain words, one message per page, and one short explanation when you point at anything (on a phone, tap it). Every easy page fits a laptop screen without scrolling. The *Expert* view holds the full evidence: tables, curves, confusion matrices, timings, input fingerprints, code references and raw API JSON. It is kept simple too: each long expert screen opens on one part and shows the rest as tabs, and every note starts as one short sentence; a click on *More* opens the full technical text (figure number, method, source). The switch is at the bottom of the menu (key `D`), and the browser remembers it.

| Key | Easy view | Expert view |
| --- | --- | --- |
| `0` | **Home**: what the app is for, and the three answers it can give | (the same page) |
| `1` | **Check a student**: click a face, read the answer and its three main reasons, then try *What if…?* | Predict |
| `2` | **Ask 5 AIs**: five models answer for the same student | Compare models |
| `3` | **Check a class**: give it a CSV file, see who needs help first | Batch CSV |
| `4` | **How good is it?**: what really happened and what the AI said, student by student; 76 of 100 right | Benchmarks |
| `5` | **Parts of the AI**: switch a part off and watch the score | Ablation study |
| `6` | **How it works**: five steps, told with a live student | Architecture & audit |
| `7` | **Try to break it**: 24 broken inputs in one click | Stress test |
| `8` | **Behind the scenes**: the trip of one request, and a speed test | System & API |

Four more pages, under *About the project* in the menu, explain the project itself. They are the same page in both views; the Expert view adds the full tables below.

| Page | What it answers |
| --- | --- |
| **Overview** | The whole project on one screen: the problem (32 of 100 students left), the idea, and the five steps from the data to the reasons |
| **The data** | Who the 4,424 students are, what happened to them, how they were shared out (learning, practice test, final exam), and whether the data is clean |
| **The features** | All 36 details in their 8 groups: choose one and see what happened to the students with each value, and how much our AI uses it |
| **Explainable AI** | The reasons for one student, from the average answer to this student's answer, plus three checks of the reasons and one warning |

| Lab Terminal feature | Where to see it (Expert view names) |
| --- | --- |
| **F1** Raw input with live inference | **01 Predict**: *What if?* sliders for the fields a teacher asks about (units passed, grades, fees, scholarship, debt, age) re-run the model while you drag (about 20 ms without SHAP, full answer with SHAP on release); each slider track is coloured by the answer at every value. *All 36 fields* has the full form in 8 groups. **03 Batch CSV** takes a whole file; the Easy version has a ready demo class of 20 invented students. |
| **F2** Baseline vs proposed on the same input | **01 Predict** runs two models on the same validated record; **02 Compare models** runs all five. Both show that the server encoded the record once (same fingerprint for every model). |
| **F3** Class, probability bars, latency, low-confidence warning, SHAP | Every result card. The warning appears below 0.60 confidence, a threshold chosen on the validation split. SHAP bars sit next to every prediction. |
| **F4** Benchmarks | **04 Benchmarks**: actual against predicted for every held-out test student (pick the model and the window of 83 students; the counts of all five models sit beside it), the five-model table, confusion matrices, ROC/PR curves, calibration, training curves, seed robustness, bootstrap tests, model specs. **05 Ablation study**: variants A to E over 5 seeds, what the final training adds, the validation-only tuning grid and the error analysis. |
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
python -m pytest                  # 146 tests: API, dataset numbers, stress files, inference parity, decoupling, NumPy engine = PyTorch
```

`requirements-full.txt` is everything (PyTorch, training, reports, tests). `requirements.txt` is only what the web app needs; it is the file Vercel installs (see *Live deployment* below).

`python app/run.py --host 0.0.0.0` lets phones on the same Wi-Fi open the demo. If port 8000 is taken, the launcher reuses a running EduGuard server or moves to the next free port.

On the easy pages the class *Enrolled* is called *Still studying* (point at it to see the official name), and the 36 SHAP effects are added up per group of fields, so that three plain reasons are enough.

Keyboard: `0` opens the start page, `1` to `8` switch screens, `D` switches Easy / Expert, `P` toggles big text (for a projector), `?` opens the help, `Ctrl+Enter` re-runs a prediction in the Expert view.

## How it is built

![System architecture](docs/figures/system_architecture.svg)

- **`app/main.py`** builds one `ModelRegistry` in FastAPI's `lifespan()` hook. `/health` reports `load_count = 1` for the life of the process, the SHA-256 check of every weight file, and `forbidden_modules_imported = []`, which proves that no training module (`self_distillation`, `train_proposed`, `ablation_study`, `losses`, `data_pipeline`, ...) was imported.
- **`src/inference.py`** is the only bridge to the models. All five networks share one fitted preprocessor, so the baseline and the proposed model always see the same 129 encoded columns.
- **`src/input_validation.py`** checks the 36 fields: impossible values are errors (HTTP 422, the field is named), unusual but possible values are warnings (HTTP 200, shown next to the prediction).
- **`src/numpy_runtime.py`** runs the same five networks with NumPy only, for the live deployment where PyTorch does not fit (next section). Locally the server uses PyTorch.
- **`app/static/`** has no framework and no CDN. The easy screens are in `js/easy/` and the expert screens in `js/views/`; both run the same 24 stress tests (`bench.js`) and the same slider rules (`whatif.js`). Every chart and drawing is SVG or CSS written by hand (`js/easy/art.js` draws the student faces and the robots), and the five photos are stored in the app, so the demo works offline. `js/truthline.js` draws the actual-against-predicted chart for both views. Each explanation is a `data-tip` text that `help.js` shows on hover, keyboard focus or tap.

### The dataset, the features and the explanations, checked

`src/dataset_analysis.py` works out every number on the four *About the project* pages and writes `experiments/dashboard/dataset.json`. `tests/test_dataset_analysis.py` counts them again from the raw CSV with plain Python, so one mistake cannot hide in both places.

**Data.** 4,424 students from the Polytechnic Institute of Portalegre (Portugal), 17 courses, enrolled from 2008/09 to 2018/19: 1,421 Dropout, 794 Enrolled, 2,209 Graduate. No empty cell, no repeated row, nobody passed more units than they took, and no student is in two splits. One weak point: 180 students, all from the course *Animation and Multimedia Design*, have only zeros in their twelve study fields. In this dataset *Dropout* also covers students who moved to another course or university.

**Features.** The strongest links with the outcome (Cramér's V) are units passed in semester 2 (0.53) and semester 1 (0.48), the semester 2 grade (0.45) and fees paid on time (0.43). Of the 870 students who passed nothing in semester 2, 84 of 100 dropped out; of those who passed six units, 7 of 100. With unpaid fees it is 87 of 100, with paid fees 25.

**Explanations.** Measured on all 664 test students with the same SHAP code that answers `/predict`:

| Check | Question | Result |
| --- | --- | --- |
| Completeness | Do the average answer and all the reasons add up to the model's answer? | mean gap 0.0006, largest 0.011 |
| Faithfulness | Does the answer change when the three strongest of the 8 groups are hidden? | −36.9 points; three random groups −15.0; the three weakest +2.7 |
| Stability | Does another background sample give the same reasons? | correlation 0.994; same strongest group for 95.9 % |
| Second method | Does permutation importance agree? | the same top three groups: semester 2, semester 1, finance; rank correlation over all 36 features 0.61 |

Semester 2 is the strongest reason for 75 of 100 test students. A reason shows what the model looked at; it does not prove why a student left.

### Live deployment (Vercel)

The web app is deployed on Vercel as one Python function (`app/main.py`), built from this repository's `main` branch on every push.

**Why there is a second engine.** A Vercel function may be at most 500 MB, and PyTorch alone installs to about 5.4 GB on Linux (the first build stopped with `LAMBDA_SIZE_EXCEEDED`). Inference does not need PyTorch: the five networks are small (36k to 216k parameters), so `src/numpy_runtime.py` runs their forward pass, the Expected Gradients SHAP (with a small reverse-mode gradient tape) and the attention rollout in NumPy. It reads the **same** files: `.pt` checkpoints through a reader that only accepts tensors and plain values, and `preprocessor.pkl` without scikit-learn, after the same SHA-256 checks against `weights_manifest.json`.

**Same answers.** On all 664 test-split students the two engines give the same predicted class for all five models (so the same accuracy), probabilities within 6e-6 and SHAP values within 3e-7 (SG-FusionNet, MLP, Residual MLP) or 1e-4 (1D-CNN and TabNet, whose max-pooling and sparsemax have kinks). Preprocessing is byte-identical and all 36 checkpoints are read value-for-value. `tests/test_numpy_runtime.py` re-checks this on every test run. Every number in the reports was produced with PyTorch.

| File | Purpose |
| --- | --- |
| `requirements.txt` | the six packages the server needs (NumPy, pandas, joblib, FastAPI, Uvicorn, python-multipart); about 95 MB installed |
| `.python-version` | Python 3.13 on Vercel |
| `vercel.json` | leaves data, docs, tests, figures, logs, ablation checkpoints and PDFs out of the function |

The engine is picked when the server starts: PyTorch if PyTorch and scikit-learn are installed, otherwise NumPy; `EDUGUARD_BACKEND=numpy` or `torch` forces one. To try the deployed setup locally: `set EDUGUARD_BACKEND=numpy` (PowerShell: `$env:EDUGUARD_BACKEND="numpy"`), then `python app/run.py`. Screen 08 (Expert) shows which engine answered. Differences on Vercel: the first request after an idle period starts the function (a few seconds; the models load in about 0.6 s), and an uploaded CSV may be at most 4.5 MB.

### The proposed model: SG-FusionNet (53,059 parameters)

![SG-FusionNet tensor diagram](experiments/figures/lab4_architecture.png)

0. **Study progress.** Ten values a tutor would look at are worked out from the encoded row, such as units passed ÷ units taken. They have no trained weights, and the model gets the same 129 columns as every baseline.
1. **Semantic group tokens.** The 36 raw fields form 8 domain groups (semester 1, semester 2, prior education, finance, demographics, enrolment, family, macro-economy). Each group's encoded columns pass through their own linear layer to a 32-d token.
2. **Group attention.** A learnable CLS token plus 2 pre-LayerNorm Transformer blocks with 4 heads let the groups interact: `[B, 9, 32]`.
3. **Global view.** A residual dense branch reads all 129 + 10 columns: 139 → 64 → 64 (residual) → 32.
4. **Gated fusion.** A sigmoid gate mixes the two views per feature: `h = g ⊙ h_attention + (1 − g) ⊙ h_dense`, then a small head gives 3 logits.
5. **Loss.** Class-balanced focal loss (β = 0.999, γ = 1) to lift the minority Enrolled class.

Hyper-parameters were picked on the validation split only (`experiments/lab4_validation_tuning.csv`, 16 configurations).

### Final training: a group teaches one network

For the Lab Terminal, SG-FusionNet was trained further (`src/self_distillation.py`). Architecture, data split and optimizer stay the same; three things are new:

1. **Study-progress inputs** (step 0 above).
2. **Averaged weights.** The saved network is a running average of the weights during training, so it depends less on the last few batches.
3. **Self-distillation.** 15 SG-FusionNets are trained first. Each one leaves out a part of the training students and then gives its opinion about exactly those students. The final network learns half from the true labels and half from the average opinion. The 15 teachers are then thrown away; the app still runs one small network.

The recipe was chosen by five-fold cross-validation on the 3,760 training and validation students, never on the test split (`src/crossval_final.py`, `experiments/final_cross_validation.csv`; 4 seeds × 5 folds):

| Model and training | Macro-F1 | Accuracy | Enrolled recall |
| --- | ---: | ---: | ---: |
| MLP | 0.703 ± 0.008 | 0.767 ± 0.004 | 0.443 |
| Residual MLP | 0.702 ± 0.002 | 0.768 ± 0.002 | 0.430 |
| 1D-CNN | 0.679 ± 0.008 | 0.735 ± 0.008 | 0.481 |
| SG-FusionNet, Lab 4 training | 0.711 ± 0.004 | 0.763 ± 0.004 | 0.521 |
| **SG-FusionNet, final** | **0.719 ± 0.004** | 0.771 ± 0.001 | **0.524** |
| MLP, same extra training (control) | 0.710 ± 0.003 | **0.776 ± 0.001** | 0.435 |
| *Not deep learning:* gradient boosting | 0.720 | 0.786 | 0.437 |
| *Not deep learning:* gradient boosting, balanced classes | 0.723 | 0.771 | 0.564 |

The final SG-FusionNet beats the three neural baselines on both measures. The control row: with the same extra training an MLP gets slightly more students right overall, but it finds far fewer Enrolled students, so its Macro-F1 stays lower. The last two rows are a reference point outside this course's topic: gradient boosted trees (scikit-learn, `experiments/final_classical_reference.csv`) reach a Macro-F1 about as high and more right answers. On a table of 4,424 students, classical methods remain very hard to beat. The variants were compared on these same students, so the cross-validation numbers of the chosen recipe are slightly optimistic; the test split below is the independent check.

## Results

All numbers come from the same locked 664-student test split (stratified 70/15/15 split of 4,424 students, seed 42, zero overlap between splits) and the same metric code (`src/metrics.py`).

| Model | Params | Accuracy | Macro-P | Macro-R | Macro-F1 | ROC-AUC | PR-AUC | Enrolled recall | CPU ms / student |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 75,523 | 0.758 | 0.701 | 0.693 | 0.697 | 0.875 | 0.735 | 0.479 | 0.21 |
| Residual MLP | 215,811 | **0.768** | 0.706 | 0.697 | 0.701 | 0.872 | 0.750 | 0.429 | 0.45 |
| 1D-CNN | 48,131 | 0.717 | 0.663 | 0.670 | 0.665 | 0.856 | 0.713 | 0.479 | 0.58 |
| TabNet | 36,008 | 0.730 | 0.665 | 0.620 | 0.623 | 0.832 | 0.680 | 0.218 | 2.06 |
| **SG-FusionNet (ours)** | 53,059 | 0.764 | **0.715** | **0.716** | **0.713** | **0.895** | **0.783** | **0.555** | 1.46 |

Averages of five training runs (seeds 42 to 46) on the same test students, which depend less on luck:

| Model | Macro-F1 | Accuracy | ROC-AUC | Enrolled recall |
| --- | ---: | ---: | ---: | ---: |
| MLP | 0.707 ± 0.012 | 0.765 | 0.884 | 0.499 |
| Residual MLP | 0.696 ± 0.016 | 0.761 | 0.882 | 0.442 |
| 1D-CNN | 0.681 ± 0.005 | 0.740 | 0.876 | 0.482 |
| TabNet | 0.642 ± 0.012 | 0.737 | 0.845 | 0.281 |
| SG-FusionNet, Lab 4 training | 0.719 ± 0.013 | 0.766 | 0.888 | 0.575 |
| **SG-FusionNet (ours)** | **0.723 ± 0.007** | **0.767** | **0.895** | **0.595** |

What the table does and does not show:

- **No model is right about everyone.** No neural network we tried got past 78 % accuracy on this data, and gradient boosting stops at 79 %. Some students with a perfect first year still leave, for reasons that none of the 36 fields records (see the five audited errors). A score near 100 % here would mean a mistake in the evaluation.
- In the single stored run the Residual MLP gets 3 more of the 664 students right (0.768 against 0.764). Over five runs SG-FusionNet is first of the five networks on every measure in the table, but the accuracy lead over the MLP is small (0.2 points).
- The single-seed Macro-F1 gain is still within noise for the two strongest baselines: a paired bootstrap (2,000 resamples) gives P(ours better) = 0.78 against the Residual MLP and 0.86 against the MLP. Against the 1D-CNN (0.99) and TabNet (1.00) it is clear. Full seed table: `experiments/lab4_seed_robustness.csv`.
- When it is sure, it can be trusted more. The 0.60 low-confidence threshold was chosen on validation. On the test split 28.2 % of students are flagged; accuracy is 86.4 % on the others (83.1 % with the Lab 4 training) and 50.8 % on the flagged ones, so the flag means "check this one by hand".
- Its probabilities are better calibrated than most baselines (expected calibration error 0.070; MLP 0.129, Residual MLP 0.077; TabNet is lower at 0.024 but less accurate).
- Its cost: about 1.5 ms per student on one CPU thread, roughly 7 times the MLP, which is still negligible next to a web request.

### Ablation (5 seeds per variant, change against the full model A)

This is the Lab 4 study: every variant, including A (Macro-F1 0.719), uses the Lab 4 training. What the final training adds is measured separately, in the cross-validation table above.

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
| GET | `/dataset` | the dataset, its 36 features and the checked explanations (built offline by `src/dataset_analysis.py`) |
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
| ![Check a class](docs/screenshots/03_batch.png) **3. Check a class**: the demo class, sorted by who needs help first | ![How good is it?](docs/screenshots/04_benchmarks.png) **4. How good is it?**: what really happened (thick line) and what the AI said (orange line); red columns are mistakes |
| ![Parts of the AI](docs/screenshots/05_ablation.png) **5. Parts of the AI**: the model without its attention part | ![How it works](docs/screenshots/06_architecture.png) **6. How it works**: the live mix of the two branches for one student |
| ![Overview](docs/screenshots/09_overview.png) **Overview**: the project in one minute | ![The data](docs/screenshots/10_data.png) **The data**: who the students are and what happened to them |
| ![The features](docs/screenshots/11_features.png) **The features**: units passed in semester 2 against the result | ![Explainable AI](docs/screenshots/12_explain.png) **Explainable AI**: the reasons for one student, added up |
| ![Try to break it](docs/screenshots/07_stress.png) **7. Try to break it**: 24 of 24 bad inputs handled | ![Behind the scenes](docs/screenshots/08_system.png) **8. Behind the scenes**: one request followed from the screen to the model and back |

The screenshots show the default *Easy* view at 1440 × 720; press `D` in the app for the *Expert* view.

## Repository map

| Folder | Contents |
| --- | --- |
| `configs/` | `config.yaml` (split, training protocol, SG-FusionNet settings), `uci697_codebook.json` (labels for every coded value) |
| `src/` | data pipeline, baselines, SG-FusionNet, loss, training, tuning, ablation, evaluation, explainability, **inference**, input validation, `numpy_runtime.py` (PyTorch-free engine for the deployment) |
| `saved_models/` | `proposed/best_model.pt` (served), `proposed/lab4_model.pt` (the network as submitted for Lab 4), `baselines/*.pt`, 25 ablation checkpoints, the final model with five seeds (`ablations/F_distilled_*`), `preprocessors/`, `weights_manifest.json` (bytes, SHA-256, provenance) |
| `experiments/` | every result table (`lab3_*`, `lab4_*`, `final_*`), figures, logs, `dashboard/benchmarks.json` and `dashboard/dataset.json` |
| `app/` | `main.py` (FastAPI), `run.py` (launcher), `static/` (HTML, CSS, JavaScript, SVG) |
| `samples/` | `unseen_student.json`, `unseen_students.csv`, `demo_students.json`, `class_demo_students.csv` (20 invented students), `stress_tests/` |
| `tests/` | `test_api.py`, `test_inference.py`, `test_numpy_runtime.py` (NumPy engine against PyTorch), `test_dataset_analysis.py` (dataset numbers recounted from the raw file) |
| `docs/` | viva guides, release notes, figures, screenshots |
| project root | `Final_Project_Report.pdf` (Lab Terminal), `Lab3_Technical_Report.pdf`, `Lab4_Experiment_Ablation_Report.pdf`, `run_app.bat`, `run_app.ps1`, Colab notebook, `requirements.txt` (web app), `requirements-full.txt` (everything), `vercel.json`, `.python-version` |

## Reproduce from scratch

```bash
python -m src.baselines.verify_weights   # Lab 3: reload the four baselines, reproduce their test scores
python -m src.tune_proposed              # validation-only sweep
python -m src.train_proposed             # SG-FusionNet, Lab 4 training -> saved_models/proposed/lab4_model.pt
python -m src.ablation_study             # 5 variants x 5 seeds (--from-saved re-scores the saved weights)
python -m src.crossval_final             # cross-validation of the final training (no test students)
python -m src.self_distillation          # final training -> saved_models/proposed/best_model.pt, seeds 42-46
python -m src.seed_robustness            # 5-seed comparison of all models (--reuse-baselines keeps the stored ones)
python -m src.evaluate_lab4              # unified comparison, curves, SHAP, failure audit
python -m src.build_input_profile        # training ranges used for input warnings
python -m src.export_dashboard           # experiments/dashboard/benchmarks.json and the demo students
python -m src.dataset_analysis           # experiments/dashboard/dataset.json: data, features, checked explanations (about 8 minutes)
python -m src.make_stress_samples        # samples/stress_tests/
python src/inference.py --model all      # command-line inference, no web server
```

`EduGuard_AI_Lab4_Colab.ipynb` runs the same steps on Google Colab, including the test suite and a live copy of the web app.

## Limitations

- One public dataset from one Portuguese institution (UCI 697). The model has not been validated on students from another university, and the macro-economic fields only take a handful of values.
- Enrolled is the hard class: recall 0.55 on test. More than one in four predictions is flagged as low confidence; those need a human look.
- SHAP values explain the model, not the student. They show what the network relies on, which is not the same as what causes dropout.
- The app is a single-process demo server without authentication. It is not meant to hold real student records. The public Vercel copy keeps no data: requests are answered and forgotten.

## Data, licence and authorship

Data: UCI *Predict Students' Dropout and Academic Success* ([doi:10.24432/C5MC89](https://doi.org/10.24432/C5MC89), CC BY 4.0); attribution in `data/README.md`.

Photos: the photo of the Department of Computer Science, COMSATS Attock, on the start page was taken by the team; it is cropped to the building and stored without camera or location data. The other four are CC0 (public domain). Sources are listed in `app/static/img/photos/CREDITS.md`. No photo shows a recognisable face, and the student faces are drawn.

Release: tag **`v3.0-terminal`** (see `docs/RELEASE_v3.0-terminal.md`). Each team member commits their own part so that the Git history shows individual authorship.
