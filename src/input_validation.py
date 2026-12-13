"""Input checking for raw student records (CLI, Python API and the web app).

Every request is checked in three layers before it reaches a network:

1. Structure: the 36 UCI fields must be present. Header names are matched
   case-insensitively, "Nationality" is accepted for the raw "Nacionality",
   and close misspellings get a suggestion.
2. Hard rules (errors, the row is not predicted): a value must be a finite
   number, binary fields must be 0 or 1, counts and codes must be whole
   numbers, and every value must lie inside its physical domain
   (for example a grade on the 0-20 scale cannot be 23).
3. Soft rules (warnings, the row is predicted but flagged): values outside
   the range seen in the training split, category codes the encoder never
   saw, rare codes, and combinations that never occur in the training data
   (for example more approved units than enrolled units).

The soft rules read saved_models/preprocessors/input_profile.json, which
src/build_input_profile.py computes from the TRAINING split only, the same
rows the saved preprocessor was fitted on. This module never reads the
dataset itself.
"""

import csv
import difflib
import io
import json
import math
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


ALIASES = {"nationality": "Nacionality"}
MAX_ROWS = 5000

BINARY_FIELDS = (
    "Daytime/evening attendance", "Displaced", "Educational special needs", "Debtor",
    "Tuition fees up to date", "Gender", "Scholarship holder", "International",
)
COUNT_SUFFIXES = ("(credited)", "(enrolled)", "(evaluations)", "(approved)", "(without evaluations)")
SEMESTERS = ("1st", "2nd")


@dataclass(frozen=True)
class Rule:
    kind: str
    low: float
    high: float
    integer: bool
    unit: str = ""

    @property
    def expected(self):
        if self.kind == "binary":
            return "0 or 1"
        low = int(self.low) if float(self.low).is_integer() else self.low
        high = int(self.high) if float(self.high).is_integer() else self.high
        whole = "a whole number " if self.integer else "a number "
        return f"{whole}from {low} to {high}{(' ' + self.unit) if self.unit else ''}"


def field_rules(schema):
    """Physical domain of every raw field. Violations are errors."""
    rules = {}
    for name in schema["raw_features"]:
        if name in schema["nominal_features"]:
            rules[name] = Rule("nominal", 0, 99999, True)
        elif name in BINARY_FIELDS:
            rules[name] = Rule("binary", 0, 1, True)
        elif name.startswith("Curricular units") and name.endswith("(grade)"):
            rules[name] = Rule("grade20", 0, 20, False, "on the 0-20 scale")
        elif name.startswith("Curricular units") and name.endswith(COUNT_SUFFIXES):
            rules[name] = Rule("count", 0, 60, True, "units")
        elif name in ("Previous qualification (grade)", "Admission grade"):
            rules[name] = Rule("grade200", 0, 200, False, "on the 0-200 scale")
        elif name == "Age at enrollment":
            rules[name] = Rule("age", 15, 100, True, "years")
        elif name == "Application order":
            rules[name] = Rule("order", 0, 9, True)
        elif name == "Unemployment rate":
            rules[name] = Rule("rate", 0, 100, False, "%")
        elif name == "Inflation rate":
            rules[name] = Rule("rate", -50, 100, False, "%")
        elif name == "GDP":
            rules[name] = Rule("rate", -50, 50, False, "%")
        else:
            raise ValueError(f"No validation rule for field {name!r}.")
    return rules


def consistency_rules():
    """Pairs that hold for every training student. Violations are warnings."""
    rules = []
    for sem in SEMESTERS:
        prefix = f"Curricular units {sem} sem "
        enrolled, approved = prefix + "(enrolled)", prefix + "(approved)"
        grade, evaluations = prefix + "(grade)", prefix + "(evaluations)"
        without = prefix + "(without evaluations)"
        label = "semester 1" if sem == "1st" else "semester 2"
        rules += [
            (f"approved_le_enrolled_{sem}", (approved, enrolled),
             lambda v, a=approved, e=enrolled: v[a] <= v[e],
             f"More approved units than enrolled units in {label}."),
            (f"grade_zero_iff_none_approved_{sem}", (grade, approved),
             lambda v, g=grade, a=approved: (v[g] > 0) == (v[a] > 0),
             f"In {label} the average grade should be 0 exactly when no unit is approved."),
            (f"evaluations_ge_approved_{sem}", (evaluations, approved),
             lambda v, ev=evaluations, a=approved: v[ev] >= v[a],
             f"Fewer evaluations than approved units in {label}."),
            (f"without_le_enrolled_{sem}", (without, enrolled),
             lambda v, w=without, e=enrolled: v[w] <= v[e],
             f"More units without evaluation than enrolled units in {label}."),
        ]
    return rules


class InputValidationError(ValueError):
    """Raised when a request cannot be predicted. Carries field-level issues."""

    def __init__(self, message, issues=None, code="invalid_input"):
        super().__init__(message)
        self.message = message
        self.code = code
        self.issues = list(issues or [])

    def to_dict(self):
        return {"code": self.code, "message": self.message, "issues": self.issues}


def issue(code, message, field=None, value=None, expected=None, severity="error", row=None):
    entry = {"code": code, "severity": severity, "message": message}
    if field is not None:
        entry["field"] = field
    if value is not None:
        entry["value"] = _json_safe(value)
    if expected is not None:
        entry["expected"] = expected
    if row is not None:
        entry["row"] = row
    return entry


def _json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        if not math.isfinite(value):
            return str(value)
        return int(value) if value.is_integer() else round(value, 6)
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    return str(value)


def _canonical(name):
    return re.sub(r"\s+", " ", str(name)).strip().casefold()


# ------------------------------------------------------------------ parsing
MAGIC = (
    (b"\x89PNG", "a PNG image"), (b"\xff\xd8\xff", "a JPEG image"), (b"GIF8", "a GIF image"),
    (b"%PDF", "a PDF document"), (b"PK\x03\x04", "a ZIP archive (an .xlsx or .docx file is a ZIP)"),
    (b"\xd0\xcf\x11\xe0", "an old Office document (.xls/.doc)"), (b"Rar!", "a RAR archive"),
    (b"\x1f\x8b", "a GZIP archive"), (b"7z\xbc\xaf", "a 7-Zip archive"),
)


def parse_csv_bytes(data, max_rows=MAX_ROWS):
    """Decode an uploaded CSV into a string DataFrame. Raises InputValidationError."""
    if not data or not data.strip():
        raise InputValidationError("The file is empty.", code="empty_file")
    for magic, kind in MAGIC:
        if data.startswith(magic):
            raise InputValidationError(
                f"This file is {kind}, not a CSV text file. Export the sheet as CSV (UTF-8) and try again.",
                code="not_csv")
    if b"\x00" in data[:8192]:
        raise InputValidationError(
            "The file contains binary data, so it is not a readable CSV. It may be corrupted.",
            code="corrupted_file")
    text = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise InputValidationError(
            "The file is not valid UTF-8 or Windows-1252 text. It may be corrupted.",
            code="corrupted_file")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise InputValidationError("The file is empty.", code="empty_file")
    header = lines[0]
    separator = max((";", ",", "\t"), key=header.count)
    if header.count(separator) == 0:
        raise InputValidationError(
            "Could not find a column separator in the first line. Use commas or semicolons "
            "between the 36 UCI column names.", code="bad_csv")
    cells = [cell.strip() for cell in next(csv.reader([header], delimiter=separator))]
    seen, repeated = set(), []
    for cell in cells:
        key = _canonical(cell)
        if key and key in seen and cell not in repeated:
            repeated.append(cell)
        seen.add(key)
    if repeated:
        raise InputValidationError(
            f"The column {repeated[0]!r} appears more than once, so the file is ambiguous."
            if len(repeated) == 1 else f"{len(repeated)} columns appear more than once, so the file is ambiguous.",
            [issue("duplicate_field", f"{name!r} is given twice. Delete one copy.", field=name) for name in repeated],
            code="duplicate_field")
    try:
        frame = pd.read_csv(io.StringIO(text), sep=separator, dtype=str, keep_default_na=False,
                            skip_blank_lines=True)
    except pd.errors.ParserError as exc:
        detail = str(exc).strip().splitlines()[-1]
        raise InputValidationError(f"The CSV is malformed: {detail}", code="bad_csv") from exc
    except pd.errors.EmptyDataError as exc:
        raise InputValidationError("The file has no columns.", code="empty_file") from exc
    if frame.empty:
        raise InputValidationError("The file has a header row but no student rows.", code="no_rows")
    if len(frame) > max_rows:
        raise InputValidationError(
            f"The file has {len(frame):,} rows; the limit is {max_rows:,} per upload.",
            code="too_many_rows")
    return frame, {"separator": {";": "semicolon", ",": "comma", "\t": "tab"}[separator],
                   "rows": int(len(frame)), "columns": int(frame.shape[1])}


# --------------------------------------------------------------- validation
class RecordValidator:
    """Check raw records against the schema, the field rules and the training profile."""

    def __init__(self, schema, preprocessor, profile=None, codebook=None):
        self.raw_features = list(schema["raw_features"])
        self.position = {name: index for index, name in enumerate(self.raw_features)}
        self.nominal = list(schema["nominal_features"])
        self.rules = field_rules(schema)
        self.profile = profile or {}
        self.codebook = codebook or {}
        encoder = preprocessor.named_transformers_["nominal"]
        self.known_codes, self.rare_codes = {}, {}
        for name, categories, infrequent in zip(
                encoder.feature_names_in_, encoder.categories_, encoder.infrequent_categories_):
            self.known_codes[name] = {int(code) for code in categories}
            self.rare_codes[name] = set() if infrequent is None else {int(code) for code in infrequent}
        self.lookup = {_canonical(name): name for name in self.raw_features}
        self.lookup.update(ALIASES)
        compliance = self.profile.get("consistency", {})
        self.consistency = [(*rule, compliance.get(rule[0], {}).get("share", 1.0))
                            for rule in consistency_rules()
                            if compliance.get(rule[0], {}).get("share", 1.0) >= 0.995]

    # ---------------------------------------------------------------- columns
    def match_columns(self, columns):
        """Map incoming column names to the raw UCI names."""
        mapping, extra = {}, []
        for column in columns:
            text = str(column)
            if text.strip() in ("Target", "target") or text.startswith("_"):
                continue
            name = self.lookup.get(_canonical(text))
            if name is None:
                extra.append(text)
            elif name in mapping.values():
                raise InputValidationError(
                    f"The column {name!r} appears more than once.",
                    [issue("duplicate_field", f"{name!r} is given twice.", field=name)],
                    code="duplicate_field")
            else:
                mapping[column] = name
        missing = [name for name in self.raw_features if name not in mapping.values()]
        if missing:
            issues = []
            for name in missing:
                guess = difflib.get_close_matches(_canonical(name), [_canonical(e) for e in extra], n=1, cutoff=0.75)
                hint = ""
                if guess:
                    original = next(e for e in extra if _canonical(e) == guess[0])
                    hint = f" Found {original!r}; did you mean {name!r}?"
                issues.append(issue("missing_field", f"{name!r} is required.{hint}", field=name))
            noun = "field is" if len(missing) == 1 else "fields are"
            raise InputValidationError(
                f"{len(missing)} required {noun} missing. Every record needs all 36 UCI fields.",
                issues, code="missing_fields")
        warnings = [issue("ignored_field", f"Column {name!r} is not a UCI field and was ignored.",
                          field=name, severity="info") for name in extra]
        return mapping, warnings

    # ----------------------------------------------------------------- values
    def coerce(self, name, value):
        """Turn one cell into a float, or return an error issue."""
        rule = self.rules[name]
        if isinstance(value, bool):
            if rule.kind == "binary":
                return float(value), None
            return None, issue("not_a_number", f"{name} must be a number, not true/false.",
                               field=name, value=value, expected=rule.expected)
        if value is None:
            return None, issue("empty_value", f"{name} is empty.", field=name, expected=rule.expected)
        if isinstance(value, (int, float, np.integer, np.floating)):
            number = float(value)
        else:
            text = str(value).strip()
            if text == "":
                return None, issue("empty_value", f"{name} is empty.", field=name, expected=rule.expected)
            lowered = text.casefold()
            if rule.kind == "binary" and lowered in ("yes", "true", "no", "false"):
                return float(lowered in ("yes", "true")), None
            if re.fullmatch(r"[-+]?\d+,\d+", text):
                text = text.replace(",", ".")
            try:
                number = float(text)
            except ValueError:
                return None, issue("not_a_number", f"{name} must be a number; got {text[:40]!r}.",
                                   field=name, value=text[:40], expected=rule.expected)
        if not math.isfinite(number):
            return None, issue("not_finite", f"{name} must be a finite number; got {number}.",
                               field=name, value=str(number), expected=rule.expected)
        return number, None

    def check_values(self, values, row=None):
        """Hard and soft checks for one record of floats. Returns (errors, warnings)."""
        errors, warnings = [], []
        complete = all(name in values for name in self.raw_features)
        for name in self.raw_features:
            if name not in values:           # already reported by coerce(); check the rest
                continue
            number, rule = values[name], self.rules[name]
            if rule.kind == "binary" and number not in (0.0, 1.0):
                errors.append(issue("not_binary", f"{name} must be 0 or 1; got {_json_safe(number)}.",
                                    field=name, value=number, expected=rule.expected, row=row))
                continue
            if rule.integer and not float(number).is_integer():
                errors.append(issue("not_integer", f"{name} must be a whole number; got {_json_safe(number)}.",
                                    field=name, value=number, expected=rule.expected, row=row))
                continue
            if not rule.low <= number <= rule.high:
                errors.append(issue("out_of_domain",
                                    f"{name} = {_json_safe(number)} is impossible; expected {rule.expected}.",
                                    field=name, value=number, expected=rule.expected, row=row))
                continue
            if rule.kind == "nominal":
                code = int(number)
                label = self.category_label(name, code)
                if code not in self.known_codes[name]:
                    warnings.append(issue(
                        "unseen_category",
                        f"{name} code {code} never appears in the training data. The encoder puts it in the "
                        f"rare-codes bucket, so the model treats it like other rare {name.lower()} values.",
                        field=name, value=code, severity="warning", row=row))
                elif code in self.rare_codes[name]:
                    warnings.append(issue(
                        "rare_category",
                        f"{name} = {code}{(' (' + label + ')') if label else ''} is rare in training; "
                        "the encoder groups it with other rare codes.",
                        field=name, value=code, severity="info", row=row))
                continue
            stats = self.profile.get("fields", {}).get(name)
            if stats and not stats["min"] <= number <= stats["max"]:
                warnings.append(issue(
                    "out_of_training_range",
                    f"{name} = {_json_safe(number)} is outside the training range "
                    f"{_json_safe(stats['min'])}-{_json_safe(stats['max'])}. The model has never seen such a "
                    "student, so treat the prediction with care.",
                    field=name, value=number, expected=f"{_json_safe(stats['min'])}-{_json_safe(stats['max'])}",
                    severity="warning", row=row))
        if not errors and complete:
            for code, fields, test, message, share in self.consistency:
                if not test(values):
                    shown = ", ".join(f"{field.split('(')[-1].rstrip(')')} = {_json_safe(values[field])}"
                                      for field in fields)
                    evidence = ("Every training record satisfies this rule." if share >= 1
                                else f"{share:.1%} of training records satisfy this rule.")
                    warnings.append(issue("inconsistent", f"{message} ({shown}). {evidence}",
                                          field=fields[0], severity="warning", row=row))
        return errors, warnings

    def category_label(self, name, code):
        categories = self.codebook.get("categories", {}).get(name)
        if isinstance(categories, str):
            categories = self.codebook.get("shared_categories", {}).get(categories, {})
        return (categories or {}).get(str(code), "")

    # ----------------------------------------------------------------- frames
    def validate_frame(self, frame, first_row_number=1):
        """Validate many records. Returns (clean float frame, per-row reports, column warnings).

        Rows with errors are kept in the report but dropped from the clean frame.
        """
        if frame is None or len(frame) == 0:
            raise InputValidationError("No student record was provided.", code="empty_input")
        if len(frame) > MAX_ROWS:
            raise InputValidationError(f"At most {MAX_ROWS:,} records can be checked at once.",
                                       code="too_many_rows")
        mapping, column_warnings = self.match_columns(list(frame.columns))
        reports, clean_rows, clean_index = [], [], []
        for position, (_, source) in enumerate(frame.iterrows()):
            row_number = first_row_number + position
            values, errors = {}, []
            for column, name in mapping.items():
                number, problem = self.coerce(name, source[column])
                if problem:
                    problem["row"] = row_number
                    errors.append(problem)
                else:
                    values[name] = number
            more_errors, warnings = self.check_values(values, row=row_number)
            errors = sorted(errors + more_errors, key=lambda item: self.position.get(item.get("field"), 99))
            if errors:
                warnings = []
            reports.append({"row": row_number, "valid": not errors, "errors": errors, "warnings": warnings})
            if not errors:
                clean_rows.append([values[name] for name in self.raw_features])
                clean_index.append(position)
        clean = pd.DataFrame(clean_rows, columns=self.raw_features, index=clean_index, dtype=np.float64)
        return clean, reports, column_warnings

    def validate_record(self, record):
        """Validate one record (a dict). Raises InputValidationError on any error."""
        if not isinstance(record, dict):
            raise InputValidationError("A student record must be a JSON object of field: value pairs.",
                                       code="bad_type")
        if not record:
            raise InputValidationError("The student record is empty.", code="empty_input")
        frame = pd.DataFrame([{key: value for key, value in record.items()}], dtype=object)
        clean, reports, column_warnings = self.validate_frame(frame)
        report = reports[0]
        if not report["valid"]:
            count = len(report["errors"])
            noun = "value needs" if count == 1 else "values need"
            for entry in report["errors"]:
                entry.pop("row", None)
            raise InputValidationError(f"{count} {noun} fixing before this student can be predicted.",
                                       report["errors"], code="invalid_values")
        for entry in report["warnings"]:
            entry.pop("row", None)
        return clean.reset_index(drop=True), column_warnings + report["warnings"]


def load_json(path):
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
