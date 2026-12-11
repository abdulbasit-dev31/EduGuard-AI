"""Create the four-page Lab 3 PDF directly from the current run outputs."""

from html import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from src.common import CLASS_NAMES, PATHS, ROOT, read_json


TEAL = colors.HexColor("#0D6A64")
INK = colors.HexColor("#172C42")
MUTED = colors.HexColor("#486274")
PALE = colors.HexColor("#ECF4F3")
LINE = colors.HexColor("#D3E2E3")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle("LabTitle", fontName="Helvetica-Bold", fontSize=26,
                          leading=30, textColor=INK, spaceAfter=8))
styles.add(ParagraphStyle("LabSub", fontName="Helvetica", fontSize=11,
                          leading=14, textColor=MUTED, spaceAfter=9))
styles.add(ParagraphStyle("LabHead", fontName="Helvetica-Bold", fontSize=13,
                          leading=16, textColor=TEAL, spaceBefore=12, spaceAfter=6))
styles.add(ParagraphStyle("LabText", fontName="Helvetica", fontSize=10,
                          leading=14, textColor=INK, spaceAfter=7))
styles.add(ParagraphStyle("LabSmall", parent=styles["LabText"], fontSize=8.2,
                          leading=11, spaceAfter=4))
styles.add(ParagraphStyle("LabCell", parent=styles["LabSmall"], spaceAfter=0))
styles.add(ParagraphStyle("LabCellHead", parent=styles["LabCell"],
                          fontName="Helvetica-Bold", textColor=colors.white))


def p(text, style="LabText"):
    return Paragraph(text, styles[style])


def table(headers, rows, widths):
    top = [p(escape(str(value)), "LabCellHead") for value in headers]
    body = [[p(str(value), "LabCell") for value in row] for row in rows]
    result = Table([top, *body], colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return result


def page_frame(canvas, document):
    canvas.saveState()
    width, height = A4
    canvas.setFillColor(TEAL)
    canvas.rect(0, height - 9, width, 9, fill=1, stroke=0)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(39, 25, "EDUGUARD AI  /  AIC380  /  LAB 3")
    canvas.drawRightString(width - 39, 25, str(document.page))
    canvas.restoreState()


def generate():
    experiments = PATHS["experiments"]
    verification = read_json(experiments / "split_verification.json")
    manifest = read_json(PATHS["manifest"])
    metrics = pd.read_csv(experiments / "lab3_baselines_table.csv")
    classes = pd.read_csv(experiments / "lab3_per_class_metrics.csv")
    matrices = read_json(experiments / "confusion_matrices.json")
    papers = read_json(ROOT / "docs" / "literature.json")
    split = verification["split_counts"]
    figures = experiments / "figures"

    width = manifest["input_dim"]
    leader = metrics.loc[metrics["macro_f1"].idxmax()]
    fastest = metrics.loc[metrics["latency_ms"].idxmin()]
    enrolled = classes[classes["class"] == "Enrolled"]
    dropout = classes[classes["class"] == "Dropout"]
    graduate = classes[classes["class"] == "Graduate"]
    missed = [sum(matrix[0][1:]) for matrix in matrices.values()]

    target = ROOT / "Lab3_Technical_Report.pdf"
    doc = SimpleDocTemplate(str(target), pagesize=A4, leftMargin=39, rightMargin=39,
                            topMargin=37, bottomMargin=41,
                            title="EduGuard AI | Lab 3 Technical Report")
    story = [
        p("EduGuard AI", "LabTitle"),
        p("Lab 3 technical report | Four deep learning baselines", "LabSub"),
        p("COMSATS University Islamabad, Attock Campus<br/>"
          "AIC380 Artificial Neural Networks &amp; Deep Learning | Instructor Maryam Bibi", "LabSmall"),
        p("Team / registration numbers ____________________________________", "LabSmall"),
        p("1. Problem and data", "LabHead"),
        p("EduGuard AI classifies one student's outcome as Dropout, Enrolled or Graduate. "
          "UCI dataset 697 contains 4,424 students from one Portuguese institution and "
          "36 raw predictors, including both first-year semesters. The outcome is recorded "
          "at the normal course duration. This is an end-of-first-year benchmark."),
        p(f"Each model receives {width} float32 features per student. The CNN views the input as "
          f"[batch, 1, {width}]. Every model emits three logits in class-map order. Training minimizes "
          "cross-entropy. TabNet adds a small entropy penalty for sparse feature selection."),
        p("2. Literature 2024-2026", "LabHead"),
        table(
            ["Journal paper", "Data", "Models and Lab 3 link", "Metrics"],
            [
                [
                    f"[{paper['tag']}] <b>{escape(paper['name'])}, {paper['year']}</b><br/>"
                    f"{escape(paper['journal'])}<br/><link href='https://doi.org/{paper['doi']}'>DOI</link>",
                    escape(paper["data"]),
                    escape(paper["method"]) + "<br/><b>" + escape(paper["mapping"]) + "</b>",
                    escape(paper["metrics"]),
                ]
                for paper in papers
            ],
            [109, 121, 194, 90],
        ),
        Spacer(1, 9),
        p("Dataset credited to Realinho, Vieira Martins, Machado and Baptista (2021), "
          "<link href='https://doi.org/10.24432/C5MC89'>UCI 697</link>, CC BY 4.0. "
          "Architecture sources include Gorishniy et al., NeurIPS 2021 (tabular residual network) "
          "and Arik &amp; Pfister, AAAI 2021 (TabNet). Literature values use their own protocols.", "LabSmall"),
        PageBreak(),
        p("Reproducible training", "LabTitle"),
        p("3. Data pipeline and split verification", "LabHead"),
        p(f"Stratified 70/15/15 split, seed {verification['seed']}. Identical raw feature rows "
          "are grouped before splitting. Integer row indices and the raw CSV SHA-256 are saved "
          "and checked on reload."),
        table(
            ["Split", "Students", *CLASS_NAMES],
            [[name.capitalize(), split[name]["total"], *(split[name][c] for c in CLASS_NAMES)]
             for name in ("train", "val", "test")],
            [110, 100, 100, 100, 104],
        ),
        Spacer(1, 10),
        p(f"The scaler and encoder saw {verification['preprocessor_fit_rows']:,} training rows. "
          f"{verification['numeric_features']} numeric columns were scaled and "
          f"{verification['one_hot_features']} one-hot columns were produced from nominal codes. "
          "The locked split passed the row-index and identical-feature overlap checks."),
        p(f"CSV SHA-256 prefix {verification['data_sha256'][:16]} | "
          f"Split SHA-256 prefix {verification['split_sha256'][:16]}", "LabSmall"),
        p("4. Four baselines and saved weights", "LabHead"),
        p("<b>MLP</b> [1, 2, 7] uses dense layers 256, 128 and 64. "
          "<b>Residual MLP</b> [4] uses three skip-connected blocks. "
          "<b>1D-CNN</b> [3] applies 32, 64 and 128 filters across the encoded feature order. "
          "<b>TabNet</b> [5, 6] uses three sparse attention steps."),
        p("Each baseline uses AdamW with learning rate 0.001 and weight decay 0.0001. "
          "Batch size is 128. The schedule reduces the learning rate when validation Macro-F1 "
          "stalls. The best validation checkpoint is saved and patience is 25 epochs "
          "within a 200-epoch cap."),
        table(
            ["Checkpoint", "Params", "MB", "Best / total", "Val Macro-F1"],
            [
                [escape(record["filename"]), f"{record['params']:,}", f"{record['size_mb']:.3f}",
                 f"{record['best_val_epoch']} / {record['epochs_trained']}",
                 f"{record['best_val_macro_f1']:.3f}"]
                for record in manifest["models"].values()
            ],
            [206, 76, 57, 80, 95],
        ),
        Spacer(1, 10),
        p("The manifest records the framework, parameters, best epoch, size and SHA-256. "
          "The verification module reloads every .pt file in evaluation mode and checks its "
          "hash and test Macro-F1. The repository includes the files needed to repeat this check."),
        p("Test indices and the shared metrics module are the inputs that carry forward to Lab 4.", "LabSmall"),
        PageBreak(),
        p("Held-out test benchmark", "LabTitle"),
        p(f"5. Comparison on {split['test']['total']} students", "LabHead"),
        p("Macro averages give each class equal weight. PR-AUC uses average precision (AP). "
          "Latency times a single already-encoded student per call on one CPU thread, "
          "after 20 warm-up calls over 300 inputs."),
        table(
            ["Model", "Params M", "Acc.", "M-P", "M-R", "M-F1", "W-F1", "ROC", "AP", "ms"],
            [
                [escape(row.model), f"{row.params_m:.3f}", f"{row.accuracy:.3f}",
                 f"{row.macro_precision:.3f}", f"{row.macro_recall:.3f}", f"{row.macro_f1:.3f}",
                 f"{row.weighted_f1:.3f}", f"{row.roc_auc_ovr:.3f}",
                 f"{row.pr_auc_ap:.3f}", f"{row.latency_ms:.3f}"]
                for row in metrics.itertuples(index=False)
            ],
            [89, 51, 41, 41, 41, 45, 45, 48, 48, 65],
        ),
        Spacer(1, 8),
        p(f"<b>{escape(leader['model'])}</b> has the highest measured test Macro-F1 "
          f"({leader['macro_f1']:.3f}). <b>{escape(fastest['model'])}</b> has the lowest "
          f"measured forward-pass latency ({fastest['latency_ms']:.3f} ms) on this runtime. "
          "Weighted precision and recall are included in the benchmark CSV.", "LabSmall"),
        Image(str(figures / "learning_curves.png"), width=448, height=253),
        p("Figure 1. Train and validation cross-entropy. Dashed lines mark the epoch selected "
          "by validation Macro-F1.", "LabSmall"),
        Image(str(figures / "enrolled_roc_pr.png"), width=448, height=144),
        p("Figure 2. One-vs-rest ROC and precision-recall curves for Enrolled.", "LabSmall"),
        PageBreak(),
        p("Errors and Lab 4 direction", "LabTitle"),
        p("6. Confusion matrices and gap analysis", "LabHead"),
        Image(str(figures / "confusion_matrices.png"), width=426, height=321),
        p("Figure 3. Counts by actual class (rows) and predicted class (columns). "
          "Cell color shows the fraction of the actual class.", "LabSmall"),
        p(f"<b>Enrolled is the smallest class.</b> Its recall is "
          f"{enrolled['recall'].min():.3f}-{enrolled['recall'].max():.3f} and its F1 is "
          f"{enrolled['f1'].min():.3f}-{enrolled['f1'].max():.3f}, compared with Graduate F1 "
          f"{graduate['f1'].min():.3f}-{graduate['f1'].max():.3f}. Lab 4 can test class-balanced loss "
          "and evaluate Enrolled recall on the locked split."),
        p(f"<b>Missed dropouts matter.</b> Recall ranges from {dropout['recall'].min():.3f} to "
          f"{dropout['recall'].max():.3f}. The models miss {min(missed)}-{max(missed)} of "
          f"{split['test']['Dropout']} true dropouts. A recall-focused loss or validation-tuned "
          "threshold can quantify the trade-off against false alerts."),
        p(f"<b>Generalization and feature order.</b> Train minus test Macro-F1 ranges from "
          f"{metrics['train_test_macro_f1_gap'].min():.3f} to "
          f"{metrics['train_test_macro_f1_gap'].max():.3f}. The CNN uses neighboring encoded columns "
          "whose order was defined for preprocessing. Lab 4 can test separate academic and context branches, "
          "regularization and an ablation for each component."),
        p("<b>Scope.</b> This historical sample comes from one institution. The model uses full first-year "
          "inputs, and the dataset lacks withdrawal timestamps needed to measure lead time for an intervention.", "LabSmall"),
    ]
    doc.build(story, onFirstPage=page_frame, onLaterPages=page_frame)
    from pypdf import PdfReader
    if len(PdfReader(target).pages) != 4:
        raise RuntimeError("The generated report should have four pages.")
    print(f"Report saved to {target.name}")
    return target


if __name__ == "__main__":
    generate()
