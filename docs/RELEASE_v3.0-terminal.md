# Release v3.0-terminal (Lab Terminal)

This release adds the deployment layer to the Lab 3 baselines and the Lab 4 SG-FusionNet. Nothing was retrained: the weights in `saved_models/` are the Lab 3 and Lab 4 checkpoints, checked against `saved_models/weights_manifest.json` every time the server starts.

## What is new since v2.0 (Lab 4)

| Area | Files |
| --- | --- |
| FastAPI backend (Track A) | `app/main.py`, `app/run.py`, `run_app.bat`, `run_app.ps1` |
| Frontend (HTML, CSS, JS, hand-made SVG, works offline) | `app/static/` |
| Inference library used by the server | `src/inference.py` (`ModelRegistry`, five predictors, audit map), `src/explainability.py` (`expected_gradients`) |
| Validation of raw input and CSV files | `src/input_validation.py`, `configs/uci697_codebook.json`, `saved_models/preprocessors/input_profile.json` |
| Benchmark data for the Benchmarks screen | `src/export_dashboard.py` → `experiments/dashboard/benchmarks.json`, `samples/demo_students.json` |
| Stress-test files | `src/make_stress_samples.py` → `samples/stress_tests/` |
| Tests | `pytest.ini`, `tests/` (108 tests) |
| Live deployment (Vercel) | `src/numpy_runtime.py` (the same models without PyTorch), `requirements.txt` (web app only), `requirements-full.txt` (everything), `.python-version`, `vercel.json`, `tests/test_numpy_runtime.py` |
| Documents | `README.md` (portfolio), `Final_Project_Report.pdf` / `.docx`, `docs/VIVA_GUIDE_FINAL.md`, `docs/figures/system_architecture.svg`, `docs/screenshots/` |

### Live deployment on Vercel

The first Vercel build failed with `LAMBDA_SIZE_EXCEEDED`: installing PyTorch made the function 5.4 GB, and the limit is 500 MB. The server now has two engines that read the same stored files. PyTorch is used wherever it is installed (every reported number comes from it). The NumPy engine in `src/numpy_runtime.py` is used on Vercel; the deployed function is about 95 MB. On all 664 test students both engines predict the same class with all five models; `tests/test_numpy_runtime.py` holds the checks. `/health` reports the `engine`, and screen 08 shows it in the Expert view.

### Smaller, with pictures

- **A start page** (`app/static/js/easy/home.js`) with one question, two buttons, a photo of a COMSATS campus and a photo for each of the three answers.
- **Every easy page fits a laptop screen without scrolling** (checked at 1536 × 690, 1366 × 620 and 1280 × 600 inside the browser, and with big text). The menu shows four pages; the other five are folded under *Learn more*.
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
python -m pytest                     # 107 passed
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
git add src/export_dashboard.py src/make_stress_samples.py experiments/dashboard/ samples/ \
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
