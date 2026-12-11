# Inference samples

These raw student records come from the **held-out Lab 3 test split**. The proposed
model never saw them during training, hyper-parameter tuning or checkpoint selection.
They are written by `python -m src.evaluate_lab4` in the original UCI 697 format.

| File | Content |
| --- | --- |
| `unseen_student.json` | One student as a JSON object with the 36 raw UCI fields (default input of `src/inference.py`). |
| `unseen_students.csv` | Three students (one per actual class) in the semicolon-separated UCI layout. The `Target` column holds the true outcome; the predictor drops it before predicting and prints it as `actual`. |

Run from the project root:

```bash
python src/inference.py
python src/inference.py --input samples/unseen_students.csv
```

To test your own student, copy `unseen_student.json`, change the values and pass it with `--input`.
Field names must match the UCI header (`Nationality` is accepted for `Nacionality`).
