"""Download UCI 697, lock row IDs and fit preprocessing on train only."""

import io
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common import CLASS_MAP, CLASS_NAMES, CONFIG, PATHS
from src.common import read_json, replace_bytes, sha256, write_json


UCI_URL = (
    "https://archive.ics.uci.edu/static/public/697/"
    "predict%2Bstudents%2Bdropout%2Band%2Bacademic%2Bsuccess.zip"
)
TARGET = "Target"
CATEGORICAL = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]
SPLITS = ("train", "val", "test")
ARTIFACTS = PATHS["preprocessors"]
SPLIT_FILE = ARTIFACTS / "split_indices.json"
PREPROCESSOR_FILE = ARTIFACTS / "preprocessor.pkl"
SCHEMA_FILE = ARTIFACTS / "feature_schema.json"


def download_data():
    path = PATHS["data"]
    if path.is_file():
        return
    try:
        with urlopen(UCI_URL, timeout=45) as response:
            payload = response.read(2_000_000)
        with ZipFile(io.BytesIO(payload)) as archive:
            data = archive.read("data.csv")
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        raise RuntimeError(
            "Download UCI dataset 697, extract data.csv to data/raw/data.csv, "
            "and rerun the data cell."
        ) from exc
    replace_bytes(path, data)


def load_raw():
    """Keep the source row order so the saved integer indices stay valid."""
    frame = pd.read_csv(PATHS["data"], sep=";", encoding="utf-8-sig")
    frame.columns = frame.columns.str.strip()
    if len(frame) != 4424 or frame.shape[1] != 37 or TARGET not in frame:
        raise ValueError("Expected the original UCI 697 CSV (4,424 rows; 36 features).")
    if frame.columns.has_duplicates or frame.isna().any().any():
        raise ValueError("The UCI 697 CSV contains missing values or duplicate headers.")
    if set(frame[TARGET]) != set(CLASS_NAMES):
        raise ValueError("Expected Dropout, Enrolled and Graduate labels.")
    # The published raw CSV spells the nationality column 'Nacionality'.
    frame = frame.rename(columns={"Nationality": "Nacionality"})
    if frame.columns.has_duplicates or not set(CATEGORICAL).issubset(frame.columns):
        raise ValueError("The CSV is missing one or more known UCI columns.")
    features = frame.drop(columns=TARGET).apply(pd.to_numeric, errors="raise")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Expected finite feature values.")
    return features, frame[TARGET].map(CLASS_MAP).to_numpy(dtype=np.int64)


def partition(features, labels):
    # Keep identical input records together if the source ever contains repeats.
    # Group membership uses only raw features. Most groups contain one student.
    representative = features.groupby(
        list(features.columns), sort=False, dropna=False
    ).ngroup().to_numpy()
    _, first = np.unique(representative, return_index=True)
    group_labels = labels[first]
    ratios = CONFIG["splits"]
    if min(ratios.values()) <= 0 or not np.isclose(sum(ratios.values()), 1):
        raise ValueError("The three split proportions must be positive and sum to 1.")
    development, test = train_test_split(
        np.arange(len(first)), test_size=ratios["test"], stratify=group_labels,
        random_state=CONFIG["seed"],
    )
    train, val = train_test_split(
        development, test_size=ratios["val"] / (1 - ratios["test"]),
        stratify=group_labels[development], random_state=CONFIG["seed"],
    )
    # Preserve the randomized group order, including between repeated runs.
    membership = pd.Series(np.arange(len(representative))).groupby(representative).agg(list)
    return {
        name: [int(row) for group in groups for row in membership[int(group)]]
        for name, groups in zip(SPLITS, (train, val, test))
    }


def validate_indices(features, labels, rows):
    if set(rows) != set(SPLITS):
        raise ValueError("The split file must contain train, val and test.")
    if any(type(row) is not int for name in SPLITS for row in rows[name]):
        raise ValueError("Every saved index must be an integer.")
    if sorted(row for name in SPLITS for row in rows[name]) != list(range(len(labels))):
        raise ValueError("The splits must partition every row exactly once.")
    for name in SPLITS:
        if set(labels[rows[name]]) != set(CLASS_MAP.values()):
            raise ValueError(f"The {name} split is missing a class.")

    group_key = pd.util.hash_pandas_object(features, index=False).to_numpy()
    overlaps = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = set(group_key[rows[left]]) & set(group_key[rows[right]])
        overlaps[f"{left}_{right}"] = len(overlap)
    if any(overlaps.values()):
        raise ValueError("Identical raw feature rows appear across two splits.")
    return overlaps


def locked_indices(features, labels, *, create=False):
    dataset_hash = sha256(PATHS["data"])
    if SPLIT_FILE.is_file():
        lock = read_json(SPLIT_FILE)
        if lock["raw_csv_sha256"] != dataset_hash:
            raise ValueError("The raw CSV differs from the one used to lock the split.")
    elif create:
        lock = {
            "raw_csv_sha256": dataset_hash,
            "seed": CONFIG["seed"],
            "ratios": CONFIG["splits"],
            "rows": partition(features, labels),
        }
    else:
        raise FileNotFoundError("Run python -m src.data_pipeline first.")
    overlaps = validate_indices(features, labels, lock["rows"])
    if not SPLIT_FILE.is_file():
        write_json(SPLIT_FILE, lock)
    return lock, overlaps


def save_preprocessor(preprocessor, path):
    stream = io.BytesIO()
    joblib.dump(preprocessor, stream, compress=3)
    replace_bytes(path, stream.getvalue())


def prepare():
    download_data()
    features, labels = load_raw()
    lock, overlaps = locked_indices(features, labels, create=True)
    train_rows = lock["rows"]["train"]
    numeric = [name for name in features if name not in CATEGORICAL]
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            (
                "nominal",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=CONFIG["preprocessing"]["min_category_frequency"],
                    sparse_output=False,
                ),
                CATEGORICAL,
            ),
        ]
    )
    preprocessor.fit(features.iloc[train_rows])
    encoded_names = preprocessor.get_feature_names_out().tolist()
    schema = {
        "raw_features": features.columns.tolist(),
        "numeric_features": numeric,
        "nominal_features": CATEGORICAL,
        "encoded_features": encoded_names,
        "input_dim": len(encoded_names),
        "class_order": CLASS_NAMES,
    }
    save_preprocessor(preprocessor, PREPROCESSOR_FILE)
    save_preprocessor(preprocessor.named_transformers_["numeric"], ARTIFACTS / "scaler.pkl")
    write_json(ARTIFACTS / "class_map.json", CLASS_MAP)
    write_json(SCHEMA_FILE, schema)

    counts = {}
    for name, indices in lock["rows"].items():
        counts[name] = {"total": len(indices)}
        counts[name].update(
            {label: int((labels[indices] == code).sum()) for label, code in CLASS_MAP.items()}
        )

    scaler = preprocessor.named_transformers_["numeric"]
    audit = {
        "seed": lock["seed"],
        "data_sha256": lock["raw_csv_sha256"],
        "split_sha256": sha256(SPLIT_FILE),
        "split_counts": counts,
        "row_index_overlap": {"train_val": 0, "train_test": 0, "val_test": 0},
        "matching_raw_rows_across_splits": overlaps,
        "preprocessor_fit_rows": int(scaler.n_samples_seen_),
        "raw_features": len(features.columns),
        "numeric_features": len(numeric),
        "one_hot_features": len(encoded_names) - len(numeric),
        "input_dim": len(encoded_names),
    }
    write_json(PATHS["experiments"] / "split_verification.json", audit)
    print(pd.DataFrame.from_dict(counts, orient="index").to_string())
    print(f"Processed input width = {audit['input_dim']}. All split overlaps are zero.")
    return audit


def load_splits(parts=SPLITS):
    """Reload saved preprocessing and transform just the requested splits."""
    features, labels = load_raw()
    lock, _ = locked_indices(features, labels)
    schema = read_json(SCHEMA_FILE)
    if schema["raw_features"] != features.columns.tolist():
        raise ValueError("The saved feature order differs from the dataset.")
    preprocessor = joblib.load(PREPROCESSOR_FILE)
    output = {}
    for name in parts:
        indices = lock["rows"][name]
        transformed = preprocessor.transform(features.iloc[indices])
        matrix = np.ascontiguousarray(transformed, dtype=np.float32)
        if matrix.shape[1] != schema["input_dim"] or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid encoded features for {name}.")
        output[name] = matrix, labels[indices]
    return output


if __name__ == "__main__":
    prepare()
