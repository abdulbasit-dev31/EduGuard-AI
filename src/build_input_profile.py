"""Write saved_models/preprocessors/input_profile.json from the TRAINING split only.

The web app and src/inference.py use this profile for soft input checks:
the range of every numeric field, a small histogram for the form, category
counts, the 10 observed macro-economic contexts and the consistency rules
that hold for every training student. The preprocessor was fitted on the
same 3,096 rows, so serving checks and preprocessing stay in parity.

    python -m src.build_input_profile

The file's SHA-256 is added to saved_models/weights_manifest.json under
"serving" so the predictor can verify it at start-up like the weights.
"""

import json

import joblib
import numpy as np

from src.common import PATHS, read_json, sha256, write_json
from src.data_pipeline import PREPROCESSOR_FILE, SCHEMA_FILE, SPLIT_FILE, load_raw
from src.input_validation import consistency_rules, field_rules


PROFILE_FILE = PATHS["preprocessors"] / "input_profile.json"
BINS = 24


def number(value):
    value = float(value)
    return int(value) if value.is_integer() else round(value, 4)


def histogram(values, integer):
    low, high = float(values.min()), float(values.max())
    if integer and high - low <= 40:
        edges = np.arange(low - 0.5, high + 1.5, 1.0)
    else:
        edges = np.linspace(low, high, BINS + 1) if high > low else np.array([low - 0.5, high + 0.5])
    counts, edges = np.histogram(values, bins=edges)
    return {"edges": [round(float(e), 4) for e in edges], "counts": counts.astype(int).tolist()}


def build():
    features, labels = load_raw()
    lock = read_json(SPLIT_FILE)
    train = features.iloc[lock["rows"]["train"]].reset_index(drop=True)
    schema = read_json(SCHEMA_FILE)
    rules = field_rules(schema)
    encoder = joblib.load(PREPROCESSOR_FILE).named_transformers_["nominal"]

    fields = {}
    for name in schema["raw_features"]:
        column = train[name].astype(float)
        rule = rules[name]
        entry = {"kind": rule.kind, "integer": bool(np.all(np.equal(np.mod(column, 1), 0)))}
        if rule.kind == "nominal":
            codes, counts = np.unique(column.astype(int), return_counts=True)
            index = list(encoder.feature_names_in_).index(name)
            infrequent = encoder.infrequent_categories_[index]
            entry.update({
                "counts": {str(int(c)): int(n) for c, n in zip(codes, counts)},
                "rare_codes": [] if infrequent is None else sorted(int(c) for c in infrequent),
                "mode": int(codes[np.argmax(counts)]),
            })
        else:
            entry.update({
                "min": number(column.min()), "max": number(column.max()),
                "p01": number(np.percentile(column, 1)), "p99": number(np.percentile(column, 99)),
                "median": number(column.median()), "mean": round(float(column.mean()), 4),
                "std": round(float(column.std(ddof=0)), 4),
                "histogram": histogram(column.to_numpy(), entry["integer"]),
            })
            if rule.kind == "binary":
                entry["share_of_ones"] = round(float(column.mean()), 4)
        fields[name] = entry

    macro = (train[["Unemployment rate", "Inflation rate", "GDP"]]
             .value_counts().reset_index(name="students").sort_values("Unemployment rate"))
    contexts = [
        {"Unemployment rate": number(row["Unemployment rate"]), "Inflation rate": number(row["Inflation rate"]),
         "GDP": number(row["GDP"]), "students": int(row["students"])}
        for _, row in macro.iterrows()
    ]

    consistency = {}
    records = train.to_dict("records")
    for code, columns, test, message in consistency_rules():
        held = sum(bool(test(record)) for record in records)
        consistency[code] = {"fields": list(columns), "message": message,
                             "share": round(held / len(records), 6), "violations": len(records) - held}

    profile = {
        "description": "Training-split statistics for soft input checks in src/input_validation.py.",
        "built_from": {
            "split": "train", "rows": int(len(train)),
            "split_sha256": sha256(SPLIT_FILE), "raw_csv_sha256": sha256(PATHS["data"]),
            "class_counts": {name: int((labels[lock["rows"]["train"]] == code).sum())
                             for code, name in enumerate(schema["class_order"])},
        },
        "fields": fields,
        "macro_contexts": contexts,
        "consistency": consistency,
    }
    write_json(PROFILE_FILE, profile)

    manifest = read_json(PATHS["manifest"])
    manifest["serving"] = {
        "input_profile.json": {
            "sha256": sha256(PROFILE_FILE),
            "bytes": PROFILE_FILE.stat().st_size,
            "built_by": "src/build_input_profile.py",
            "built_from": "train split only (3,096 rows), same rows as preprocessor.pkl",
        },
    }
    write_json(PATHS["manifest"], manifest)
    broken = {code: entry["violations"] for code, entry in consistency.items() if entry["violations"]}
    print(f"Wrote {PROFILE_FILE.relative_to(PATHS['data'].parents[2])} "
          f"({len(fields)} fields, {len(contexts)} macro contexts).")
    print("Consistency rules broken by training rows:", json.dumps(broken) if broken else "none")
    return profile


if __name__ == "__main__":
    build()
