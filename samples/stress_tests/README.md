# Stress-test files

Built by `python -m src.make_stress_samples` from held-out TEST students. Upload any of them on the
**Batch CSV** screen, or press *Run all* on the **Stress test** screen. Every file must produce a
clear message in the page, never a traceback.

| File | Case | Expected |
|---|---|---|
| `01_valid_uci_semicolon.csv` | Valid file, UCI format: Six held-out students in the original UCI layout: semicolon separator, Target column included. | HTTP 200 |
| `02_valid_comma_reordered.csv` | Valid file, other dialect: Comma separator, columns in reverse order, lower-case headers, no Target. Columns are matched by name. | HTTP 200 |
| `03_missing_columns.csv` | Missing columns: Course, GDP and Age at enrollment were deleted. The alert must name all three. | HTTP 422 `missing_fields` |
| `04_empty.csv` | Empty file: A 0-byte file. | HTTP 400 `empty_file` |
| `05_header_only.csv` | Header but no rows: Only the header line. | HTTP 400 `no_rows` |
| `06_corrupted_bytes.csv` | Corrupted bytes: Binary noise with NUL bytes saved under a .csv name. | HTTP 400 `corrupted_file` |
| `07_photo_renamed.csv` | Image renamed to .csv: A real PNG image whose extension was changed to .csv; detected from its first bytes. | HTTP 415 `not_csv` |
| `08_spreadsheet.xlsx` | Excel workbook: An .xlsx file. The upload accepts CSV only and says how to export one. | HTTP 415 `unsupported_file_type` |
| `09_notes.txt` | Plain text, not a table: A .txt file with prose and no separators. | HTTP 400 `bad_csv` |
| `10_invalid_values.csv` | Impossible values in some rows: Row 2 has age 120 and Debtor = 3; row 3 has a text grade and an empty GDP. Row 1 is fine. Bad rows are reported cell by cell and skipped; the good row is still scored. | HTTP 200 |
| `11_outliers.csv` | Outlier rows: Legal but extreme: age 95, admission grade 199, 45 enrolled units; and a row with more approved than enrolled units. Scored, with out-of-range and consistency warnings. | HTTP 200 |
| `12_unseen_categories.csv` | Unseen category codes: Course 9999, application mode 77 and nationality 999 never occur in training. They map to the encoder's rare bucket and are flagged. | HTTP 200 |
| `13_excel_eu_decimals.csv` | Excel export with decimal commas: European Excel style: semicolons and decimal commas (12,5). Parsed correctly. | HTTP 200 |
| `14_duplicate_column.csv` | Duplicate column: The Course column appears twice, so the file is ambiguous. | HTTP 422 `duplicate_field` |
| `15_too_many_rows.csv` | Too many rows: 5,001 rows; one upload is capped at 5,000. | HTTP 413 `too_many_rows` |
