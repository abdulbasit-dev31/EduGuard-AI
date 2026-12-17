# Inference samples

Unless the table says otherwise, these raw student records come from the **held-out Lab 3 test split**. The proposed
model never saw them during training, hyper-parameter tuning or checkpoint selection.
They are written by `python -m src.evaluate_lab4` in the original UCI 697 format.

| File | Content |
| --- | --- |
| `unseen_student.json` | One student as a JSON object with the 36 raw UCI fields (default input of `src/inference.py`). |
| `unseen_students.csv` | Three students (one per actual class) in the semicolon-separated UCI layout. The `Target` column holds the true outcome; the predictor drops it before predicting and prints it as `actual`. |
| `demo_students.json` | The eleven presets of the web app (Lab Terminal): six test-split students chosen for the demo (confident dropout, steady graduate, an Enrolled student only SG-FusionNet gets right, a borderline case, a five-model split vote, a mature evening student) and the five most confident errors of the error analysis. Each entry stores its test row index and true outcome. Written by `python -m src.export_dashboard`. |
| `class_demo_students.csv` | **Invented, not from the dataset:** twenty made-up students of one intake, for the live demo (*Check a class*, button *Check the demo class*). There is no `Target` column, so the app predicts but does not score accuracy. The names in `_Student` are invented too. `_Student` and `_Profile` are notes for the reader; the app skips columns that start with `_`. |
| `stress_tests/` | Fifteen files for the unseen-input stress test (valid, missing columns, empty, corrupted, an image renamed `.csv`, an Excel file, outliers, unseen category codes, European decimals, too many rows, ...). `manifest.json` gives the HTTP status and error code the API must return for each; `stress_tests/README.md` explains them. Written by `python -m src.make_stress_samples`. |

Run from the project root:

```bash
python src/inference.py
python src/inference.py --input samples/unseen_students.csv
```

In the web app (`python app/run.py`), 01 Predict loads the presets, 03 Batch CSV accepts any of the CSV files, and 07 Stress test runs every file in `stress_tests/` against the live API.

To test your own student, copy `unseen_student.json`, change the values and pass it with `--input`.
Field names must match the UCI header (`Nationality` is accepted for `Nacionality`).
