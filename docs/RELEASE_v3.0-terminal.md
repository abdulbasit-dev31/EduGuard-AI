# Release v3.0-terminal (Lab Terminal)

This release adds the deployment layer to the Lab 3 baselines and the Lab 4 SG-FusionNet. The four baselines are the Lab 3 checkpoints, unchanged. SG-FusionNet was trained further for the final version (see *Final training* below); the Lab 4 network is kept as `saved_models/proposed/lab4_model.pt`. Every served file is checked against `saved_models/weights_manifest.json` when the server starts.

## What is new since v2.0 (Lab 4)

| Area | Files |
| --- | --- |
| FastAPI backend (Track A) | `app/main.py`, `app/run.py`, `run_app.bat`, `run_app.ps1` |
| Frontend (HTML, CSS, JS, hand-made SVG, works offline) | `app/static/` |
| Inference library used by the server | `src/inference.py` (`ModelRegistry`, five predictors, audit map), `src/explainability.py` (`expected_gradients`) |
| Validation of raw input and CSV files | `src/input_validation.py`, `configs/uci697_codebook.json`, `saved_models/preprocessors/input_profile.json` |
| Benchmark data for the Benchmarks screen | `src/export_dashboard.py` → `experiments/dashboard/benchmarks.json`, `samples/demo_students.json` |
| Dataset, feature and explanation analysis | `src/dataset_analysis.py` → `experiments/dashboard/dataset.json`, served by `GET /dataset`; recounted in `tests/test_dataset_analysis.py` |
| Stress-test files | `src/make_stress_samples.py` → `samples/stress_tests/` |
| Tests | `pytest.ini`, `tests/` (146 tests) |
| Live deployment (Vercel) | `src/numpy_runtime.py` (the same models without PyTorch), `requirements.txt` (web app only), `requirements-full.txt` (everything), `.python-version`, `vercel.json`, `tests/test_numpy_runtime.py` |
| Documents | `README.md` (portfolio), `Final_Project_Report.pdf` / `.docx`, `docs/VIVA_GUIDE_FINAL.md`, `docs/figures/system_architecture.svg`, `docs/screenshots/` |

### Final training of SG-FusionNet

- **What changed** (`src/self_distillation.py`): ten study-progress inputs computed inside the network, averaged weights, and self-distillation from 15 cross-fitted SG-FusionNets. The app still runs one small network (53,059 parameters).
- **How it was chosen** (`src/crossval_final.py`): five-fold cross-validation on training and validation students only. Macro-F1 0.711 → 0.719 and accuracy 0.763 → 0.771 against the Lab 4 training. The table also shows an MLP with the same extra training, which reaches a higher accuracy (0.776) but a lower Macro-F1 (0.710). Gradient boosting, scored on the same folds as a reference outside deep learning, reaches 0.786 accuracy and 0.720 Macro-F1.
- **Test result**, seed 42: Macro-F1 0.705 → 0.713, accuracy 0.756 → 0.764, ROC-AUC 0.885 → 0.895. Five-seed mean: Macro-F1 0.723, accuracy 0.767, first among the five models on both.
- **Where it shows in the app:** *Parts of the AI* has an *Extra lessons* card; the expert Ablation screen has the cross-validation table. *How good is it?* now compares the models by the average of five training runs, and its hover text gives the single run as well.
- The example students, the five audited errors and all figures were made again from the new network. `Lab3_Technical_Report.pdf` and `Lab4_Experiment_Ablation_Report.pdf` stay as submitted.

### Live deployment on Vercel

The first Vercel build failed with `LAMBDA_SIZE_EXCEEDED`: installing PyTorch made the function 5.4 GB, and the limit is 500 MB. The server now has two engines that read the same stored files. PyTorch is used wherever it is installed (every reported number comes from it). The NumPy engine in `src/numpy_runtime.py` is used on Vercel; the deployed function is about 95 MB. On all 664 test students both engines predict the same class with all five models; `tests/test_numpy_runtime.py` holds the checks. `/health` reports the `engine`, and screen 08 shows it in the Expert view.

### Overview, the data, the features, Explainable AI

- **Four new pages** under *About the project* (`app/static/js/easy/overview.js`, `data.js`, `features.js`, `explain.js`). Each fits a laptop screen; the Expert view adds the full tables.
- **Every number is worked out from the real file** by `src/dataset_analysis.py` and counted a second time, with other code, in `tests/test_dataset_analysis.py`. Two runs of the analysis gave identical numbers.
- **The explanations were tested** on all 664 test students: they add up to the answer (largest gap 1.1 points), hiding the three strongest groups lowers the answer by 36.9 points against 15.0 for three random groups, and another background sample names the same strongest group for 95.9 %.
- **Corrected:** the app said a dropout "leaves university". In this dataset a student who moves to another course or university counts too, so it now says "leaves the course without finishing".

### What really happened, a simpler expert view, our department

- **Actual against predicted** (`app/static/js/truthline.js`): every held-out test student as one point, with two lines, what really happened and what the chosen model said, like measured and predicted values in a forecast. Model and window (83 students) can be chosen; red columns are mistakes; pointing shows one student, clicking opens the student. It leads *How good is it?* and the Overview tab of *Benchmarks*, where the counts of all five models sit beside it.
- **Exact answers in the export:** `test_set.predicted` holds each model's answer from the unrounded probabilities. The rounded probabilities made two TabNet students look tied, so counting from them gave 484 instead of 485 correct; the five-AI vote counts changed by one student (415 instead of 416 unanimous). Every page now counts with the exact answers, and `tests/test_dataset_analysis.py` checks that they give every confusion matrix.
- **A simpler expert view:** Ablation, Architecture, Stress test, System and Compare are split into tabs (one part at a time instead of pages up to 6,000 pixels long); *Benchmarks* moved the confusion matrix and the score per metric into a *Confusion & metrics* tab. Notes start as one short sentence, and *More* opens the full technical text. Nothing was removed.
- **Our department:** the start page shows a photo of the Department of Computer Science, COMSATS Attock, taken by the team (cropped to the building, saved without camera or location data), instead of the drawing.

### Smaller, with pictures

- **A start page** (`app/static/js/easy/home.js`) with one question, two buttons, a photo of the COMSATS Attock Computer Science department and a photo for each of the three answers.
- **Every easy page fits a laptop screen without scrolling** (checked at 1536 × 690, 1366 × 620 and 1280 × 600 inside the browser, and with big text). The menu shows the start page and the three tools; the rest is folded under *About the project* and *Learn more*.
- **Faces instead of codes.** Six example students have an invented name and a drawn face that looks sad, calm or happy with the answer. The five models are small robots. All drawings are SVG (`app/static/js/easy/art.js`).
- **Three reasons instead of five.** The SHAP effects of the 36 fields are added up per group (they are additive, so nothing is lost); *Semester 2: passed 0 of 7 subjects* replaces a list of column names. The expert screen still shows every field.
- **Plainer words.** *Enrolled* is called *Still studying* and *units* are *subjects*; the official terms appear when you point at them.
- **Photo licences** are in `app/static/img/photos/CREDITS.md`.

### Easy view for everyone

- **Eight new easy screens** (`app/static/js/easy/`), now the default, written for people who have never heard of a neural network: *Check a student*, *Ask 5 AIs*, *Check a class*, *How good is it?*, *Parts of the AI*, *How it works*, *Try to break it*, *Behind the scenes*.
- **An explanation on everything.** Point at a word, bar, button or picture, reach it with the keyboard, or tap it on a phone: a short bubble says what it means (`help.js`).
- **The expert screens are unchanged in content.** The menu switch (key `D`) opens the expert version of the page you are on.
- **Web-app look.** White menu with icons, larger text, cards, one blue for actions and one colour per result. The three result colours were checked for colour-blind readers. On a phone the menu folds into a button.
- **Demo class.** `samples/class_demo_students.csv` holds 20 invented students; one click in *Check a class* runs them.

### Interface pass for the class demo (expert screens)

- **01 Predict:** *What if?* sliders for units passed, grades, fees, scholarship, debt and age. While dragging, the model answers without SHAP (about 20 ms); on release the full answer with SHAP comes back. Each slider track is coloured by the answer at every value (one `POST /predict/batch` call of about 100 what-if rows). Example students are one-click chips; the full 36-field form is one tab away.
- **Calmer palette:** softer class colours, outline tags, only the winning class coloured in probability bars.
- **Corrections found during the pass:** numbers that end in 5 now round half away from zero (MLP accuracy 0.758, as in the report, not 0.757); ablation means and t-tests are computed from the per-seed runs instead of re-rounding stored means (C Macro-F1 +0.002, D Enrolled recall −0.055); the Architecture screen no longer claims a checksum mismatch stops the server (it starts, loads no model and answers 503 `models_unavailable`); "Approved units" reads "Units passed".

## Checklist before tagging

Run these from the project root; all must pass.

```bash
python -m pytest                     # 146 passed
python src/inference.py --model all --no-explain   # five predictions, "Decoupling check passed"
python app/run.py                    # opens the app; 08 System shows 5 models, load_count 1
```

`saved_models/weights_manifest.json` gained a `serving` entry in this release (the SHA-256 of `input_profile.json`, which the server checks at start-up), so commit it together with `src/inference.py` and the profile.

## Commits and the tag

The commit audit checks that each member committed their own work, so every member commits from their own machine or with their own identity:

```bash
git config user.name  "Your Name"
git config user.email "your-github-email@example.com"
```

A split that matches the code (see `docs/VIVA_GUIDE_FINAL.md`, "Git commit audit"):

```bash
# Member A: serving backend
git add app/main.py app/run.py app/__init__.py src/inference.py src/explainability.py src/input_validation.py \
        configs/uci697_codebook.json saved_models/weights_manifest.json saved_models/preprocessors/input_profile.json \
        src/build_input_profile.py src/numpy_runtime.py requirements.txt requirements-full.txt .python-version vercel.json \
        pytest.ini tests/ run_app.bat run_app.ps1
git commit -m "serve: FastAPI app, model registry loaded once, input validation and tests"

# Member B: web frontend
git add app/static/ docs/figures/ docs/screenshots/
git commit -m "ui: eight-screen demo app with live SHAP, compare, batch, benchmarks and stress test"

# Member C: evidence and documents
git add src/export_dashboard.py src/dataset_analysis.py src/make_stress_samples.py experiments/dashboard/ samples/ \
        README.md Final_Project_Report.pdf Final_Project_Report.docx docs/VIVA_GUIDE_FINAL.md \
        docs/RELEASE_v3.0-terminal.md EduGuard_AI_Lab4_Colab.ipynb
git commit -m "docs: benchmark export, stress files, final report, portfolio README and viva guide"
```

Smaller commits are better than these three large ones if you have time; the messages should say what changed.

Then tag and push:

```bash
git tag -a v3.0-terminal -m "Lab Terminal: FastAPI web app, tests, final technical report"
git push origin main
git push origin v3.0-terminal
```

The Lab Terminal release lives in `https://github.com/abdulbasit-dev31/EduGuard-AI` (`origin`); the Lab 4 repository `v2.0-lab4` keeps the earlier history.

## Size

The project without `.venv/` and `.git/` is about 17 MB (13 MB as a ZIP); the largest folder is `saved_models/` (6.9 MB, 30 checkpoints). No file is above GitHub's 100 MB limit, so Git LFS is not needed.
