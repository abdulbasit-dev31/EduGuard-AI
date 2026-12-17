"""Analyse the dataset, its 36 features and the model's explanations for the web app.

Offline script; the web server never imports it. It writes one JSON file that
GET /dataset returns and the pages Overview, The data, The features and
Explainable AI draw:

    experiments/dashboard/dataset.json

Parts of the file
    dataset       size, quality checks, outcome counts, splits (all 4,424 students)
    fields        for each of the 36 features: range, outcome counts per value,
                  strength of the link with the outcome (Cramer's V), SHAP and
                  permutation importance
    explanations  SHAP over the 664 test students, plus four checks of it:
                  it adds up, it points at what matters, it is stable, and it
                  agrees with a second method

The explanations come from the same code that answers POST /predict (Expected
Gradients, 100 background rows x 16 path points), so the pages and the live
answers cannot disagree. Nothing here is used to train, tune or choose a model.

    python -m src.dataset_analysis
"""

import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.common import CLASS_NAMES, CONFIG, PATHS, read_json, write_json
from src.data_pipeline import SPLIT_FILE, load_raw, load_splits
from src.explainability import aggregate_to_raw
from src.inference import PROPOSED_KEY, SHAP_STEPS, ModelRegistry
from src.proposed_model import GROUP_SHORT_NAMES, SEMANTIC_GROUPS

OUTPUT = PATHS["experiments"] / "dashboard" / "dataset.json"
SEED = CONFIG["seed"]
PERMUTATIONS = 30
RANDOM_DRAWS = 10
REMOVED = 3             # how many groups the deletion test removes
LARGEST = 6             # categories shown one by one; the rest are added together
SEM = {"1st": "Curricular units 1st sem", "2nd": "Curricular units 2nd sem"}

# Where the number line is cut for the charts: (lowest, highest, label), both ends included.
TOP = float("inf")
_SEM_CUTS = {
    "approved": [(0, 0, "Passed nothing"), (1, 2, "Passed 1 or 2"), (3, 4, "Passed 3 or 4"), (5, 5, "Passed 5"),
                 (6, 6, "Passed 6"), (7, TOP, "Passed 7 or more")],
    "grade": [(0, 0, "No grade (passed nothing)"), (0.001, 11.4999, "Below 11.5"), (11.5, 12.4999, "11.5 to 12.5"),
              (12.5, 13.4999, "12.5 to 13.5"), (13.5, TOP, "13.5 or more")],
    "enrolled": [(0, 0, "Took no subjects"), (1, 5, "Took 1 to 5"), (6, 6, "Took 6"), (7, 7, "Took 7"),
                 (8, TOP, "Took 8 or more")],
    "evaluations": [(0, 0, "No exams"), (1, 5, "1 to 5 exams"), (6, 7, "6 or 7 exams"), (8, 10, "8 to 10 exams"),
                    (11, TOP, "11 or more")],
    "without evaluations": [(0, 0, "None"), (1, TOP, "1 or more")],
    "credited": [(0, 0, "None"), (1, TOP, "1 or more")],
}
CUTS = {f"{prefix} ({what})": cuts for prefix in SEM.values() for what, cuts in _SEM_CUTS.items()} | {
    "Age at enrollment": [(17, 19, "17 to 19 years"), (20, 24, "20 to 24 years"), (25, 29, "25 to 29 years"),
                          (30, 39, "30 to 39 years"), (40, TOP, "40 or older")],
    "Application order": [(0, 1, "First choice"), (2, 2, "Second choice"), (3, 3, "Third choice"),
                          (4, TOP, "Fourth or later")],
    "Previous qualification (grade)": [(0, 119.999, "Below 120"), (120, 129.999, "120 to 130"),
                                       (130, 139.999, "130 to 140"), (140, 149.999, "140 to 150"), (150, TOP, "150 or more")],
    "Admission grade": [(0, 109.999, "Below 110"), (110, 119.999, "110 to 120"), (120, 129.999, "120 to 130"),
                        (130, 139.999, "130 to 140"), (140, TOP, "140 or more")],
    "Unemployment rate": [(0, 9.999, "Below 10%"), (10, 12.999, "10% to 13%"), (13, TOP, "Above 13%")],
    "Inflation rate": [(-TOP, -0.0001, "Prices fell"), (0, 1.999, "Rose up to 2%"), (2, TOP, "Rose more than 2%")],
    "GDP": [(-TOP, -0.0001, "Economy shrank"), (0, 0.999, "Grew up to 1%"), (1, TOP, "Grew more than 1%")],
}
YES_NO = {
    "Daytime/evening attendance": ("Evening classes", "Daytime classes"),
    "Displaced": ("Studies near home", "Studies away from home"),
    "Educational special needs": ("No special needs", "Has special needs"),
    "Debtor": ("Owes no money", "Owes money"),
    "Tuition fees up to date": ("Fees not paid on time", "Fees paid on time"),
    "Gender": ("Women", "Men"),
    "Scholarship holder": ("No scholarship", "Has a scholarship"),
    "International": ("From Portugal", "From another country"),
}
# Short plain names for the long official labels of the largest categories.
PLAIN = {
    "1st phase, general contingent": "Normal way, 1st round",
    "2nd phase, general contingent": "Normal way, 2nd round",
    "3rd phase, general contingent": "Normal way, 3rd round",
    "Over 23 years old": "Entry for people over 23",
    "Change of course": "Changed course",
    "Technological specialization diploma holders": "With a technical diploma",
    "Holders of other higher courses": "Already had a degree",
    "Secondary education": "Finished school (12 years)",
    "Secondary education (12th year)": "Finished school (12 years)",
    "Technological specialization course": "Technical course",
    "Basic education 1st cycle (4th/5th year)": "4 to 5 years of school",
    "Basic education 2nd cycle (6th-8th year)": "6 to 8 years of school",
    "Basic education 3rd cycle (9th-11th year)": "9 to 11 years of school",
    "Higher education, degree": "University degree",
    "Higher education, degree (1st cycle)": "University degree (new system)",
    "Higher education, bachelor's degree": "Bachelor's degree",
    "Professional higher technical course": "Higher technical course",
    "Other, 11th year of schooling": "11 years of school",
    "Unskilled workers": "Simple manual work",
    "Administrative staff": "Office work",
    "Personal services, security and sales workers": "Services and sales",
    "Intermediate-level technicians and professions": "Technicians",
    "Specialists in intellectual and scientific activities": "Specialists and teachers",
    "Skilled industry, construction and craft workers": "Skilled trades, building",
    "Machine operators and assembly workers": "Machine operators",
    "Armed forces professions": "Armed forces",
    "Facto union": "Living together",
    "Santomean": "São Toméan",
}
OTHERS = "All others"


def r(value, digits=4):
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


# ------------------------------------------------------------------ dataset
def slices(values, labels, name, options):
    """Cut one feature into a few named parts and count the outcomes in each."""
    if name in YES_NO:
        parts = [(label, values == code) for code, label in enumerate(YES_NO[name])]
    elif name in CUTS:
        parts = [(label, (values >= low) & (values <= high)) for low, high, label in CUTS[name]]
    else:
        counts = values.value_counts()
        largest = counts.index[:LARGEST] if len(counts) > LARGEST else counts.index
        parts = [(PLAIN.get(options[int(code)], options[int(code)]), values == code) for code in largest]
        if len(counts) > LARGEST:
            parts.append((OTHERS, ~values.isin(largest)))
    table = []
    for label, mask in parts:
        counts = np.bincount(labels[mask.to_numpy()], minlength=3)
        table.append({"label": label, "n": int(counts.sum()), "outcomes": [int(c) for c in counts]})
    if sum(part["n"] for part in table) != len(values):
        raise ValueError(f"The parts of {name} do not cover every student exactly once.")
    return table


def cramers_v(table):
    """Strength of the link between the parts of a feature and the outcome: 0 none, 1 perfect."""
    observed = np.array([part["outcomes"] for part in table if part["n"]], dtype=float)
    expected = observed.sum(1, keepdims=True) * observed.sum(0, keepdims=True) / observed.sum()
    chi2 = ((observed - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / (observed.sum() * (min(observed.shape) - 1))))


def related_pairs(features, n=6):
    """The pairs of number features that rise and fall together the most (Spearman)."""
    ordered = [name for name in features if name in CUTS or name in YES_NO]
    table = features[ordered].rank().corr().to_numpy()
    first, second = np.triu_indices(len(ordered), k=1)
    strongest = np.argsort(-np.abs(table[first, second]))[:n]
    return [{"a": ordered[first[i]], "b": ordered[second[i]], "rank_correlation": r(table[first[i], second[i]])}
            for i in strongest]


def dataset_facts(features, labels, lock):
    digest = hashlib.sha256(PATHS["data"].read_bytes()).hexdigest()
    everything = features.assign(Target=labels)
    age = features["Age at enrollment"]
    study = [c for c in features if c.startswith("Curricular units")]
    empty = (features[study] == 0).all(axis=1)
    impossible = sum(int((features[f"{s} (approved)"] > features[f"{s} (enrolled)"]).sum()) for s in SEM.values())
    ungraded = sum(int(((features[f"{s} (approved)"] == 0) != (features[f"{s} (grade)"] == 0)).sum()) for s in SEM.values())
    rows = {name: np.asarray(index) for name, index in lock["rows"].items()}
    return {
        "name": "Predict Students' Dropout and Academic Success (UCI 697)",
        "source": "Polytechnic Institute of Portalegre, Portugal",
        "url": "https://doi.org/10.24432/C5MC89",
        "paper": "https://doi.org/10.3390/data7110146",
        "license": "CC BY 4.0",
        "joined": "2008/09 to 2018/19",
        "sha256": digest,
        "students": len(features),
        "features": features.shape[1],
        "groups": len(SEMANTIC_GROUPS),
        "courses": int(features["Course"].nunique()),
        "outcomes": [int(c) for c in np.bincount(labels, minlength=3)],
        "splits": {name: [int(c) for c in np.bincount(labels[index], minlength=3)] for name, index in rows.items()},
        "quality": {
            "missing_cells": int(everything.isna().sum().sum()),
            "duplicate_rows": int(everything.duplicated().sum()),
            "passed_more_than_taken": impossible,
            "grade_without_pass": ungraded,
            "students_in_two_splits": int(len(features) != len(set(np.concatenate(list(rows.values()))))),
            "empty_study_records": int(empty.sum()),
            "empty_by_course": {str(int(c)): int(n) for c, n in features.loc[empty, "Course"].value_counts().items()},
        },
        "age": {"youngest": int(age.min()), "median": int(age.median()), "oldest": int(age.max()),
                "share_20_or_younger": r((age <= 20).mean())},
        "women": int((features["Gender"] == 0).sum()),
        "men": int((features["Gender"] == 1).sum()),
        "from_portugal": int((features["International"] == 0).sum()),
        "macro_years": int(features[["Unemployment rate", "Inflation rate", "GDP"]].drop_duplicates().shape[0]),
        "related_pairs": related_pairs(features),
    }


# ------------------------------------------------------------- explanations
class Explained:
    """The stored SG-FusionNet, its test predictions and their SHAP values."""

    def __init__(self):
        self.registry = ModelRegistry(backend="torch")
        self.predictor = self.registry.get(PROPOSED_KEY)
        self.encoded, self.labels = load_splits(("test",))["test"]
        self.names = list(self.predictor.raw_features)
        self.owners = np.asarray(self.predictor.owners)
        self.groups = [GROUP_SHORT_NAMES[g] for g in SEMANTIC_GROUPS]
        group_of = {name: GROUP_SHORT_NAMES[g] for g, fields in SEMANTIC_GROUPS.items() for name in fields}
        self.to_group = np.array([[float(group_of[n] == g) for g in self.groups] for n in self.names])
        self.column_group = np.array([self.groups.index(group_of[o]) for o in self.owners])
        self.probabilities = self.forward(self.encoded)
        self.predicted = self.probabilities.argmax(axis=1)
        self.rows = np.arange(len(self.encoded))
        self.background = self.predictor.background
        self.base = np.asarray(self.predictor.base_values, dtype=float)
        self.shap = self.attributions(self.background)                                # [664, 36, 3]
        self.by_group = np.einsum("nfc,fg->ngc", self.shap, self.to_group)            # [664, 8, 3]
        self.for_answer = self.by_group[self.rows, :, self.predicted]                 # [664, 8]

    def forward(self, matrix):
        parts = [self.predictor.engine.probabilities(np.ascontiguousarray(matrix[i:i + 4096], dtype=np.float32))
                 for i in range(0, len(matrix), 4096)]
        return np.concatenate(parts).astype(float)

    def attributions(self, background):
        steps = SHAP_STEPS[PROPOSED_KEY]
        encoded = [self.predictor.engine.attributions(row[None], background, steps) for row in self.encoded]
        return aggregate_to_raw(np.concatenate(encoded), self.owners, self.names)


def adds_up(x):
    """Base value + all SHAP values should give the probability of the model."""
    gap = np.abs(x.base[None] + x.shap.sum(axis=1) - x.probabilities)
    return {"mean": r(gap.mean(), 5), "largest": r(gap.max(), 5),
            "students_within_one_point": r((gap.max(axis=1) <= 0.01).mean())}


def deletion(x):
    """Take the three strongest groups away from each answer (their values are replaced by those
    of 100 other students) and compare with three groups drawn at random and the three weakest."""
    rng = np.random.default_rng(SEED)
    before = x.probabilities[x.rows, x.predicted]
    # Strongest = raises the chance of the given answer the most.
    ranking = np.argsort(-x.for_answer, axis=1)

    def drop(removed):
        after = np.empty(len(x.rows))
        for i in x.rows:
            mixed = np.repeat(x.encoded[i][None], len(x.background), axis=0)
            columns = np.isin(x.column_group, removed[i])
            mixed[:, columns] = x.background[:, columns]
            after[i] = x.forward(mixed)[:, x.predicted[i]].mean()
        return before - after

    strongest = drop(ranking[:, :REMOVED])
    weakest = drop(ranking[:, -REMOVED:])
    chance = np.mean([drop(np.array([rng.permutation(len(x.groups))[:REMOVED] for _ in x.rows]))
                      for _ in range(RANDOM_DRAWS)], axis=0)
    return {"groups_removed": REMOVED, "chance_before": r(before.mean()), "strongest": r(strongest.mean()),
            "random": r(chance.mean()), "weakest": r(weakest.mean()), "random_draws": RANDOM_DRAWS,
            "strongest_beats_random": r((strongest > chance).mean())}


def stability(x):
    """Explain every test student again with 100 other training students as the comparison."""
    train = load_splits(("train",))["train"][0]
    other = train[np.random.default_rng(SEED + 1).choice(len(train), len(x.background), replace=False)]
    again = np.einsum("nfc,fg->ngc", x.attributions(other), x.to_group)[x.rows, :, x.predicted]
    ours = x.for_answer
    agree = [np.corrcoef(a, b)[0, 1] for a, b in zip(ours, again)]
    same = np.abs(ours).argmax(axis=1) == np.abs(again).argmax(axis=1)
    return {"correlation": r(np.mean(agree)), "same_strongest_group": r(same.mean())}


def permutation(x):
    """Mix up one feature (or group) among the students and see how much worse the model gets."""
    rng = np.random.default_rng(SEED)

    def scores(matrix):
        guess = x.forward(matrix).argmax(axis=1)
        return f1_score(x.labels, guess, average="macro"), accuracy_score(x.labels, guess)

    start = np.array(scores(x.encoded))

    def loss(columns):
        runs = []
        for _ in range(PERMUTATIONS):
            mixed = x.encoded.copy()
            mixed[:, columns] = x.encoded[rng.permutation(len(x.encoded))][:, columns]
            runs.append(start - scores(mixed))
        return np.mean(runs, axis=0)

    return (start, {name: loss(x.owners == name) for name in x.names},
            [loss(x.column_group == i) for i in range(len(x.groups))])


def rank_correlation(a, b):
    return r(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def build():
    features, labels = load_raw()
    lock = read_json(SPLIT_FILE)
    facts = dataset_facts(features, labels, lock)
    x = Explained()
    schema = {f["name"]: f for g in x.registry.field_schema()["groups"] for f in g["fields"]}

    (f1_before, accuracy_before), field_loss, group_loss = permutation(x)
    magnitude = np.abs(x.shap).mean(axis=0)                                            # [36, 3]
    answer = np.abs(x.shap[x.rows, :, x.predicted]).mean(axis=0)
    test_rows = features.iloc[lock["rows"]["test"]].reset_index(drop=True)

    fields = []
    for group, names in SEMANTIC_GROUPS.items():
        for name in names:
            i, values, field = x.names.index(name), features[name], schema[name]
            options = {o["code"]: o["label"] for o in field.get("options", [])}
            parts = slices(values, labels, name, options)
            ordered = field["kind"] != "nominal"
            fields.append({
                "name": name, "group": GROUP_SHORT_NAMES[group], "kind": field["kind"],
                "distinct": int(values.nunique()),
                "range": [r(values.min(), 2), r(values.median(), 2), r(values.mean(), 2), r(values.max(), 2)] if ordered else None,
                "parts": parts,
                "link": r(cramers_v(parts)),
                "shap": r(answer[i], 5),
                "shap_by_class": [r(v, 5) for v in magnitude[i]],
                # Does a higher value go with a higher (+) or lower (-) chance of Dropout in the model?
                "dropout_direction": rank_correlation(test_rows[name], x.shap[:, i, 0]) if ordered and values.nunique() > 1 else None,
                "permutation_f1": r(field_loss[name][0], 5),
                "permutation_accuracy": r(field_loss[name][1], 5),
            })
    shap_rank, permutation_rank = [f["shap"] for f in fields], [f["permutation_f1"] for f in fields]
    group_shap = np.abs(x.for_answer).mean(axis=0)
    top = np.abs(x.for_answer).argmax(axis=1)
    groups = [{
        "short": short,
        "shap": r(group_shap[g], 5),
        "strongest_for": r((top == g).mean()),
        "mean_by_answer": [r(x.by_group[x.predicted == c][:, g, c].mean(), 5) for c in range(3)],
        "permutation_f1": r(group_loss[g][0], 5),
        "permutation_accuracy": r(group_loss[g][1], 5),
    } for g, short in enumerate(x.groups)]
    lab4 = pd.read_csv(PATHS["experiments"] / "lab4_shap_global.csv").set_index("feature")["mean_abs_shap_total"]
    total = {f["name"]: sum(f["shap_by_class"]) for f in fields}

    result = {
        "generated_by": "python -m src.dataset_analysis",
        "classes": list(CLASS_NAMES),
        "dataset": facts,
        "fields": fields,
        "explanations": {
            "model": "SG-FusionNet",
            "method": "Expected Gradients (SHAP values of the probabilities), the same code as POST /predict",
            "students": len(x.rows), "background_rows": len(x.background), "path_steps": SHAP_STEPS[PROPOSED_KEY],
            "base_values": [r(v) for v in x.base],
            "answers": [int(c) for c in np.bincount(x.predicted, minlength=3)],
            "groups": groups,
            "adds_up": adds_up(x),
            "deletion": deletion(x),
            "stability": stability(x),
            "agreement": {
                "permutation_repeats": PERMUTATIONS,
                "macro_f1": r(f1_before), "accuracy": r(accuracy_before),
                "rank_correlation_permutation": rank_correlation(shap_rank, permutation_rank),
                "rank_correlation_lab4_gradientshap": rank_correlation(
                    [total[n] for n in lab4.index], lab4.to_numpy()),
            },
        },
    }
    write_json(OUTPUT, result)
    return result


def main():
    result = build()
    facts, explained = result["dataset"], result["explanations"]
    print(f"{facts['students']:,} students, {facts['features']} features, outcomes {facts['outcomes']}")
    print("quality:", facts["quality"])
    for group in sorted(explained["groups"], key=lambda g: -g["shap"]):
        print(f"  {group['short']:<12} mean |SHAP| {group['shap']:.3f}   F1 loss when mixed up {group['permutation_f1']:+.3f}"
              f"   strongest for {group['strongest_for']:.0%}")
    for name in ("adds_up", "deletion", "stability", "agreement"):
        print(f"{name}: {explained[name]}")
    print(f"Wrote {OUTPUT.relative_to(PATHS['experiments'].parent)} ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
