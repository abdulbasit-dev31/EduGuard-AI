"""Build the stress-test files for the Lab Terminal defense (unseen stress test).

Writes samples/stress_tests/: valid CSVs in two dialects, broken files of every
kind the web app must survive, and rows with impossible or unusual values, plus
manifest.json with the outcome each file must produce. The web app's Stress test
screen and tests/test_api.py both run every file against the live API.

Rows come from the held-out TEST split (via experiments/dashboard/benchmarks.json),
so no file contains a training example.

    python -m src.make_stress_samples
"""

import csv
import io
import json
import struct
import zipfile
import zlib

from src.common import PATHS, ROOT, read_json

OUT = PATHS["samples"] / "stress_tests"


def test_rows(count):
    dashboard = read_json(PATHS["experiments"] / "dashboard" / "benchmarks.json")
    table = dashboard["test_set"]
    fields = table["fields"]
    rows = []
    for values, actual, source in zip(table["records"][:count], table["actual"][:count], table["rows"][:count]):
        rows.append({"record": dict(zip(fields, values)), "actual": actual, "source_row": source})
    return fields, rows


def write_csv(name, header, rows, sep=";"):
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=sep, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    (OUT / name).write_text(buffer.getvalue(), encoding="utf-8")


def tiny_png():
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    raw = b"\x00\xb4\x43\x2d"
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def tiny_xlsx():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        archive.writestr("xl/workbook.xml", '<?xml version="1.0"?><workbook/>')
    return buffer.getvalue()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fields, rows = test_rows(12)
    header = fields + ["Target"]
    value = lambda r, f: r["record"][f]
    cases = []

    def case(file, title, kind, expect_status, expect_code, detail, expect=None):
        cases.append({"file": file, "title": title, "kind": kind, "expect_status": expect_status,
                      "expect_code": expect_code, "detail": detail, "expect": expect or {}})

    write_csv("01_valid_uci_semicolon.csv", header,
              [[value(r, f) for f in fields] + [r["actual"]] for r in rows[:6]])
    case("01_valid_uci_semicolon.csv", "Valid file, UCI format", "valid", 200, None,
         "Six held-out students in the original UCI layout: semicolon separator, Target column included.",
         {"valid": 6, "invalid": 0})

    shuffled = list(reversed(fields))
    write_csv("02_valid_comma_reordered.csv", [f.lower() for f in shuffled],
              [[value(r, f) for f in shuffled] for r in rows[:4]], sep=",")
    case("02_valid_comma_reordered.csv", "Valid file, other dialect", "valid", 200, None,
         "Comma separator, columns in reverse order, lower-case headers, no Target. Columns are matched by name.",
         {"valid": 4, "invalid": 0})

    dropped = {"Course", "GDP", "Age at enrollment"}
    kept = [f for f in fields if f not in dropped]
    write_csv("03_missing_columns.csv", kept, [[value(r, f) for f in kept] for r in rows[:3]])
    case("03_missing_columns.csv", "Missing columns", "invalid", 422, "missing_fields",
         "Course, GDP and Age at enrollment were deleted. The alert must name all three.")

    (OUT / "04_empty.csv").write_bytes(b"")
    case("04_empty.csv", "Empty file", "invalid", 400, "empty_file", "A 0-byte file.")

    write_csv("05_header_only.csv", header, [])
    case("05_header_only.csv", "Header but no rows", "invalid", 400, "no_rows", "Only the header line.")

    garbage = bytes((i * 73 + 11) % 256 for i in range(600)).replace(b";", b"\x00")
    (OUT / "06_corrupted_bytes.csv").write_bytes(garbage)
    case("06_corrupted_bytes.csv", "Corrupted bytes", "invalid", 400, "corrupted_file",
         "Binary noise with NUL bytes saved under a .csv name.")

    (OUT / "07_photo_renamed.csv").write_bytes(tiny_png())
    case("07_photo_renamed.csv", "Image renamed to .csv", "invalid", 415, "not_csv",
         "A real PNG image whose extension was changed to .csv; detected from its first bytes.")

    (OUT / "08_spreadsheet.xlsx").write_bytes(tiny_xlsx())
    case("08_spreadsheet.xlsx", "Excel workbook", "invalid", 415, "unsupported_file_type",
         "An .xlsx file. The upload accepts CSV only and says how to export one.")

    (OUT / "09_notes.txt").write_text("Meeting notes\nRemember to check the dropout list before Friday\n", encoding="utf-8")
    case("09_notes.txt", "Plain text, not a table", "invalid", 400, "bad_csv",
         "A .txt file with prose and no separators.")

    bad = [[value(r, f) for f in fields] for r in rows[:3]]
    bad[1][fields.index("Age at enrollment")] = 120
    bad[1][fields.index("Debtor")] = 3
    bad[2][fields.index("Admission grade")] = "abc"
    bad[2][fields.index("GDP")] = ""
    write_csv("10_invalid_values.csv", fields, bad)
    case("10_invalid_values.csv", "Impossible values in some rows", "rows", 200, None,
         "Row 2 has age 120 and Debtor = 3; row 3 has a text grade and an empty GDP. Row 1 is fine. "
         "Bad rows are reported cell by cell and skipped; the good row is still scored.",
         {"valid": 1, "invalid": 2})

    out = [[value(r, f) for f in fields] for r in rows[3:5]]
    out[0][fields.index("Age at enrollment")] = 95
    out[0][fields.index("Admission grade")] = 199
    out[0][fields.index("Curricular units 1st sem (enrolled)")] = 45
    out[1][fields.index("Curricular units 2nd sem (approved)")] = 20
    out[1][fields.index("Curricular units 2nd sem (enrolled)")] = 6
    write_csv("11_outliers.csv", fields, out)
    case("11_outliers.csv", "Outlier rows", "rows", 200, None,
         "Legal but extreme: age 95, admission grade 199, 45 enrolled units; and a row with more approved than "
         "enrolled units. Scored, with out-of-range and consistency warnings.",
         {"valid": 2, "invalid": 0, "warnings": True})

    unseen = [[value(r, f) for f in fields] for r in rows[5:7]]
    unseen[0][fields.index("Course")] = 9999
    unseen[1][fields.index("Application mode")] = 77
    unseen[1][fields.index("Nacionality")] = 999
    write_csv("12_unseen_categories.csv", fields, unseen)
    case("12_unseen_categories.csv", "Unseen category codes", "rows", 200, None,
         "Course 9999, application mode 77 and nationality 999 never occur in training. They map to the "
         "encoder's rare bucket and are flagged.", {"valid": 2, "invalid": 0, "warnings": True})

    eu = []
    for r in rows[7:9]:
        eu.append([str(value(r, f)).replace(".", ",") if isinstance(value(r, f), float) else value(r, f) for f in fields])
    write_csv("13_excel_eu_decimals.csv", fields, eu)
    case("13_excel_eu_decimals.csv", "Excel export with decimal commas", "valid", 200, None,
         "European Excel style: semicolons and decimal commas (12,5). Parsed correctly.",
         {"valid": 2, "invalid": 0})

    dup = fields + ["Course"]
    write_csv("14_duplicate_column.csv", dup, [[value(r, f) for f in fields] + [value(r, "Course")] for r in rows[:2]])
    case("14_duplicate_column.csv", "Duplicate column", "invalid", 422, "duplicate_field",
         "The Course column appears twice, so the file is ambiguous.")

    many = [[value(rows[i % len(rows)], f) for f in fields] for i in range(5001)]
    write_csv("15_too_many_rows.csv", fields, many)
    case("15_too_many_rows.csv", "Too many rows", "invalid", 413, "too_many_rows",
         "5,001 rows; one upload is capped at 5,000.")

    manifest = {
        "description": "Stress-test files for the web app. expect_status is the HTTP status the API must "
                       "return; expect_code the error code shown in the UI alert.",
        "built_by": "src/make_stress_samples.py",
        "cases": cases,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    lines = ["# Stress-test files", "",
             "Built by `python -m src.make_stress_samples` from held-out TEST students. Upload any of them on the",
             "**Batch CSV** screen, or press *Run all* on the **Stress test** screen. Every file must produce a",
             "clear message in the page, never a traceback.", "",
             "| File | Case | Expected |", "|---|---|---|"]
    for c in cases:
        outcome = f"HTTP {c['expect_status']}" + (f" `{c['expect_code']}`" if c["expect_code"] else "")
        lines.append(f"| `{c['file']}` | {c['title']}: {c['detail']} | {outcome} |")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} stress files to {OUT.relative_to(ROOT).as_posix()}/")


if __name__ == "__main__":
    main()
