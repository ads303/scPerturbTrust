from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas


OUT_PDF = Path(__file__).with_name("method_validation_comparison_manuscript_clean.pdf")

PAGE_W, PAGE_H = landscape(letter)

FONT = "Helvetica"
FONT_BOLD = "Helvetica-Bold"

INK = colors.HexColor("#1D2733")
TEXT = colors.HexColor("#293542")
MUTED = colors.HexColor("#667585")
RULE = colors.HexColor("#C7CED8")
LIGHT_RULE = colors.HexColor("#E8ECF1")
ROW_TINT = colors.HexColor("#FBFCFE")

PRIMARY = colors.HexColor("#1D5C96")
PRIMARY_TINT = colors.HexColor("#EDF5FC")
VALIDATION = colors.HexColor("#247846")
VALIDATION_TINT = colors.HexColor("#EFF8F2")
RATIONALE = colors.HexColor("#8B5A14")
RATIONALE_TINT = colors.HexColor("#FFF7E8")


def wrap_lines(text: str, font: str, size: float, max_width: float) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        line = words[0]
        for word in words[1:]:
            candidate = f"{line} {word}"
            if stringWidth(candidate, font, size) <= max_width:
                line = candidate
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def draw_wrapped(
    c: canvas.Canvas,
    text: str,
    x: float,
    y_top: float,
    width: float,
    font: str = FONT,
    size: float = 7.7,
    leading: float | None = None,
    color: colors.Color = TEXT,
) -> float:
    leading = leading or size * 1.22
    c.setFont(font, size)
    c.setFillColor(color)
    y = y_top
    for line in wrap_lines(text, font, size, width):
        c.drawString(x, y, line)
        y -= leading
    return y


def draw_panel_title(c: canvas.Canvas, label: str, title: str, x: float, y: float) -> None:
    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 9.5)
    c.drawString(x, y, label)
    c.setFont(FONT_BOLD, 9.0)
    c.drawString(x + 20, y, title)


def draw_header_text(c: canvas.Canvas, text: str, x: float, y: float, width: float, color: colors.Color) -> None:
    c.setFillColor(color)
    c.setFont(FONT_BOLD, 8.2)
    c.drawCentredString(x + width / 2, y, text)


def draw_table(c: canvas.Canvas) -> None:
    left = 44
    top = 490
    table_w = PAGE_W - 88
    header_h = 25
    row_heights = [50, 54, 56, 56, 52]
    col_w = [94, 202, 202, table_w - 94 - 202 - 202]
    xs = [left]
    for w in col_w[:-1]:
        xs.append(xs[-1] + w)

    # Header tints.
    header_y = top - header_h
    header_specs = [
        ("Stage", colors.HexColor("#F3F5F8"), MUTED),
        ("Primary manuscript analysis", PRIMARY_TINT, PRIMARY),
        ("C2S validation analysis", VALIDATION_TINT, VALIDATION),
        ("Validation logic", RATIONALE_TINT, RATIONALE),
    ]
    for x, w, (label, fill, line_color) in zip(xs, col_w, header_specs):
        c.setFillColor(fill)
        c.rect(x, header_y, w, header_h, stroke=0, fill=1)
        draw_header_text(c, label, x, header_y + 8, w, line_color)

    # Rules.
    c.setStrokeColor(RULE)
    c.setLineWidth(0.9)
    c.line(left, top, left + table_w, top)
    c.line(left, header_y, left + table_w, header_y)

    rows = [
        (
            "Data",
            "Norman Perturb-seq; GEARS simulation split; held-out single and combinatorial perturbations.",
            "Jurkat Perturb-seq (GSE264667); held-out single-gene targets chosen to cover GO-C compartments.",
            "Tests portability of feature-performance patterns in an independent cell system and perturbation panel.",
        ),
        (
            "Predictor",
            "Direct expression predictor (scGPT/scGenePT): perturbation -> predicted numeric expression response.",
            "Generative Cell2Sentence: control-cell sentence + target gene -> perturbed sentence -> reconstructed expression.",
            "Uses a different model modality, reducing dependence on one architecture.",
        ),
        (
            "Performance score",
            "Per-perturbation Pearson correlation between predicted and observed delta expression on a fixed observed DE20 set.",
            "Per-target delta-expression correlations after reconstruction: r_all, r_top20, and r_top50.",
            "Both produce one performance outcome per perturbation/target, but by intentionally distinct scoring rules.",
        ),
        (
            "Feature map",
            "GO-C compartments; seen/unseen and combo status; STRING connectivity; CollecTRI TF target counts; cc richness/diversity.",
            "Matched GO-C compartments; C2S train-seen/unseen status; STRING degree; CollecTRI TF target count; cc richness/diversity.",
            "Keeps the biological interpretability vocabulary comparable across methods.",
        ),
        (
            "Statistical readout",
            "Fig. 2 feature associations; Fig. 3 correlation heatmap, m1/m2/m3 interaction modeling, Fig. 3B, SHAP.",
            "C2S feature-level plots, heatmap, and m1/m2/m3 interaction modeling using C2S performance scores.",
            "Assesses concordance in feature associations and interactions, not exact numeric replication.",
        ),
    ]

    y = header_y
    for i, (row, h) in enumerate(zip(rows, row_heights)):
        y_next = y - h
        if i % 2 == 0:
            c.setFillColor(ROW_TINT)
            c.rect(left, y_next, table_w, h, stroke=0, fill=1)

        c.setStrokeColor(LIGHT_RULE)
        c.setLineWidth(0.6)
        c.line(left, y_next, left + table_w, y_next)
        for x in xs[1:]:
            c.line(x, y_next, x, y)

        stage, primary, validation, rationale = row
        c.setFillColor(INK)
        c.setFont(FONT_BOLD, 7.9)
        stage_lines = wrap_lines(stage, FONT_BOLD, 7.9, col_w[0] - 18)
        sy = y - 18
        for line in stage_lines:
            c.drawString(xs[0] + 10, sy, line)
            sy -= 9.2

        text_y = y - 16
        draw_wrapped(c, primary, xs[1] + 10, text_y, col_w[1] - 20, size=7.35, leading=8.8)
        draw_wrapped(c, validation, xs[2] + 10, text_y, col_w[2] - 20, size=7.35, leading=8.8)
        draw_wrapped(c, rationale, xs[3] + 10, text_y, col_w[3] - 20, size=7.35, leading=8.8)
        y = y_next

    # Outer and vertical rules, deliberately light.
    c.setStrokeColor(RULE)
    c.setLineWidth(0.8)
    c.line(left, y, left + table_w, y)
    c.line(left, top, left, y)
    c.line(left + table_w, top, left + table_w, y)
    for x in xs[1:]:
        c.line(x, top, x, y)


def draw_bullet_block(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    width: float,
    heading: str,
    items: list[str],
    color: colors.Color,
) -> None:
    c.setFillColor(color)
    c.setFont(FONT_BOLD, 8.8)
    c.drawString(x, y_top, heading)

    y = y_top - 16
    for item in items:
        c.setFillColor(color)
        c.circle(x + 3, y + 3.5, 1.5, stroke=0, fill=1)
        y = draw_wrapped(c, item, x + 12, y + 6.5, width - 12, size=7.55, leading=8.8)
        y -= 4.8


def draw_matched_panel(c: canvas.Canvas) -> None:
    left = 44
    right = PAGE_W - 44
    top = 185
    bottom = 66
    mid = (left + right) / 2

    c.setStrokeColor(RULE)
    c.setLineWidth(0.8)
    c.line(left, top, right, top)
    c.setStrokeColor(LIGHT_RULE)
    c.line(mid, top - 16, mid, bottom + 4)

    left_items = [
        "Interpretability question: which biological/network features track model performance?",
        "Feature families: GO-C, STRING, CollecTRI, cc richness/diversity.",
        "Output class: feature distributions, network scatter plots, and interaction models.",
        "Unit of analysis: one score per perturbation/target.",
    ]
    right_items = [
        "Dataset/cell state: Norman versus Jurkat.",
        "Model family: direct expression prediction versus C2S sentence reconstruction.",
        "Perturbation panel: single/combo held-out perturbations versus selected single-gene targets.",
        "Metric: fixed DE20 Pearson versus C2S delta-correlations over available/top-changing genes.",
    ]

    draw_bullet_block(c, left + 18, top - 28, mid - left - 45, "Matched by design", left_items, PRIMARY)
    draw_bullet_block(c, mid + 24, top - 28, right - mid - 42, "Orthogonal by design", right_items, VALIDATION)


def draw_takeaway(c: canvas.Canvas) -> None:
    left = 82
    bottom = 26
    width = PAGE_W - 164
    height = 28
    c.setStrokeColor(RATIONALE)
    c.setFillColor(RATIONALE_TINT)
    c.setLineWidth(0.75)
    c.roundRect(left, bottom, width, height, 4, stroke=1, fill=1)

    c.setFillColor(RATIONALE)
    c.setFont(FONT_BOLD, 7.6)
    c.drawString(left + 13, bottom + 15.7, "Reader takeaway")
    c.setFillColor(TEXT)
    c.setFont(FONT, 7.45)
    c.drawString(
        left + 112,
        bottom + 15.7,
        "Aligned features and outputs plus distinct data/model/metric choices make C2S an orthogonal validation of",
    )
    c.drawString(
        left + 112,
        bottom + 7.0,
        "feature-performance patterns, rather than a perturbation-level replication experiment.",
    )


def build_pdf(path: Path) -> None:
    c = canvas.Canvas(str(path), pagesize=landscape(letter))
    c.setTitle("Orthogonal C2S validation of feature-performance interpretability")

    c.setFillColor(colors.white)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    # Figure title/subtitle are sized to read as manuscript figure text, not a slide header.
    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 13.4)
    c.drawString(44, 574, "Orthogonal C2S validation of feature-performance interpretability")
    c.setFillColor(MUTED)
    c.setFont(FONT, 8.3)
    c.drawString(
        44,
        558,
        "The validation preserves the interpretability question and output class while changing dataset, model family, and score construction.",
    )

    draw_panel_title(c, "A", "Method-to-validation architecture", 44, 522)
    draw_table(c)

    draw_panel_title(c, "B", "Elements aligned for comparison versus varied for orthogonality", 44, 203)
    draw_matched_panel(c)
    draw_takeaway(c)

    c.showPage()
    c.save()


if __name__ == "__main__":
    build_pdf(OUT_PDF)
    print(f"Saved {OUT_PDF.resolve()}")
