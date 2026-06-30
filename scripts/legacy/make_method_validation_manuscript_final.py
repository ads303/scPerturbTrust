from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas


OUT_PDF = Path(__file__).with_name("method_validation_comparison_manuscript_final.pdf")

PAGE_W, PAGE_H = landscape(letter)
FONT = "Helvetica"
FONT_BOLD = "Helvetica-Bold"

INK = colors.HexColor("#1B2633")
TEXT = colors.HexColor("#273443")
MUTED = colors.HexColor("#687789")
RULE = colors.HexColor("#B8C2CD")
LIGHT_RULE = colors.HexColor("#E3E8EE")
ROW_TINT = colors.HexColor("#FAFBFD")

PRIMARY = colors.HexColor("#195A91")
PRIMARY_TINT = colors.HexColor("#EAF3FB")
VALIDATION = colors.HexColor("#20733F")
VALIDATION_TINT = colors.HexColor("#ECF7EF")
LOGIC = colors.HexColor("#87540E")
LOGIC_TINT = colors.HexColor("#FFF5E6")


def wrap_lines(text: str, font: str, size: float, max_width: float) -> list[str]:
    wrapped: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            wrapped.append("")
            continue
        line = words[0]
        for word in words[1:]:
            candidate = f"{line} {word}"
            if stringWidth(candidate, font, size) <= max_width:
                line = candidate
            else:
                wrapped.append(line)
                line = word
        wrapped.append(line)
    return wrapped


def draw_wrapped(
    c: canvas.Canvas,
    text: str,
    x: float,
    y_top: float,
    width: float,
    font: str = FONT,
    size: float = 8.05,
    leading: float = 9.55,
    color: colors.Color = TEXT,
) -> float:
    c.setFont(font, size)
    c.setFillColor(color)
    y = y_top
    for line in wrap_lines(text, font, size, width):
        c.drawString(x, y, line)
        y -= leading
    return y


def draw_panel_title(c: canvas.Canvas, label: str, title: str, x: float, y: float) -> None:
    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 11.0)
    c.drawString(x, y, label)
    c.setFont(FONT_BOLD, 10.0)
    c.drawString(x + 22, y, title)


def draw_table(c: canvas.Canvas) -> float:
    left = 40
    table_w = PAGE_W - 80
    top = 545
    header_h = 29
    row_heights = [61, 66, 67, 67, 61]
    col_w = [108, 208, 208, table_w - 108 - 208 - 208]
    xs = [left]
    for w in col_w[:-1]:
        xs.append(xs[-1] + w)

    header_y = top - header_h
    headers = [
        ("Stage", colors.HexColor("#F3F6F9"), MUTED),
        ("Primary manuscript analysis", PRIMARY_TINT, PRIMARY),
        ("C2S validation analysis", VALIDATION_TINT, VALIDATION),
        ("Interpretation for validation", LOGIC_TINT, LOGIC),
    ]

    for x, w, (label, fill, color) in zip(xs, col_w, headers):
        c.setFillColor(fill)
        c.rect(x, header_y, w, header_h, stroke=0, fill=1)
        c.setFillColor(color)
        c.setFont(FONT_BOLD, 8.9)
        c.drawCentredString(x + w / 2, header_y + 10.5, label)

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
    for i, (row, row_h) in enumerate(zip(rows, row_heights)):
        y_next = y - row_h
        if i % 2 == 0:
            c.setFillColor(ROW_TINT)
            c.rect(left, y_next, table_w, row_h, stroke=0, fill=1)

        c.setStrokeColor(LIGHT_RULE)
        c.setLineWidth(0.55)
        c.line(left, y_next, left + table_w, y_next)
        for x in xs[1:]:
            c.line(x, y_next, x, y)

        stage, primary, validation, logic = row
        c.setFillColor(INK)
        c.setFont(FONT_BOLD, 8.45)
        sy = y - 18
        for line in wrap_lines(stage, FONT_BOLD, 8.45, col_w[0] - 20):
            c.drawString(xs[0] + 11, sy, line)
            sy -= 10.0

        text_y = y - 18
        draw_wrapped(c, primary, xs[1] + 11, text_y, col_w[1] - 22)
        draw_wrapped(c, validation, xs[2] + 11, text_y, col_w[2] - 22)
        draw_wrapped(c, logic, xs[3] + 11, text_y, col_w[3] - 22)
        y = y_next

    c.setStrokeColor(RULE)
    c.setLineWidth(0.8)
    c.line(left, y, left + table_w, y)
    c.line(left, top, left, y)
    c.line(left + table_w, top, left + table_w, y)
    for x in xs[1:]:
        c.line(x, top, x, y)

    return y


def draw_alignment_panel(c: canvas.Canvas, y_top: float) -> None:
    left = 40
    right = PAGE_W - 40
    table_w = right - left
    top = y_top
    header_h = 22
    row_h = 18.3
    col_w = table_w / 2
    bottom = top - header_h - 4 * row_h

    # Header row uses the same visual grammar as panel A.
    headers = [
        ("Matched by design", PRIMARY_TINT, PRIMARY),
        ("Orthogonal by design", VALIDATION_TINT, VALIDATION),
    ]
    for i, (label, fill, color) in enumerate(headers):
        x = left + i * col_w
        c.setFillColor(fill)
        c.rect(x, top - header_h, col_w, header_h, stroke=0, fill=1)
        c.setFillColor(color)
        c.setFont(FONT_BOLD, 9.0)
        c.drawCentredString(x + col_w / 2, top - header_h + 7.9, label)

    rows = [
        (
            "Question: shared feature-performance interpretability question.",
            "Data: Norman versus Jurkat biological context.",
        ),
        (
            "Features: GO-C, STRING, CollecTRI, cc richness/diversity.",
            "Predictor: direct expression model versus C2S reconstruction.",
        ),
        (
            "Outputs: feature distributions, scatter plots, m1/m2/m3 interactions.",
            "Panel: held-out single/combo perturbations versus selected single-gene targets.",
        ),
        (
            "Unit: one performance score per perturbation or target.",
            "Score: fixed DE20 Pearson versus C2S delta-correlations.",
        ),
    ]

    y = top - header_h
    for idx, (matched, orthogonal) in enumerate(rows):
        y_next = y - row_h
        if idx % 2 == 0:
            c.setFillColor(ROW_TINT)
            c.rect(left, y_next, table_w, row_h, stroke=0, fill=1)

        c.setStrokeColor(LIGHT_RULE)
        c.setLineWidth(0.55)
        c.line(left, y_next, right, y_next)
        c.line(left + col_w, y_next, left + col_w, y)

        draw_wrapped(c, matched, left + 12, y - 12.1, col_w - 24, size=7.9, leading=8.8)
        draw_wrapped(c, orthogonal, left + col_w + 12, y - 12.1, col_w - 24, size=7.9, leading=8.8)
        y = y_next

    c.setStrokeColor(RULE)
    c.setLineWidth(0.8)
    c.line(left, top, right, top)
    c.line(left, top - header_h, right, top - header_h)
    c.line(left, bottom, right, bottom)
    c.line(left, top, left, bottom)
    c.line(right, top, right, bottom)
    c.line(left + col_w, top, left + col_w, bottom)


def draw_takeaway(c: canvas.Canvas) -> None:
    left = 75
    bottom = 14
    width = PAGE_W - 150
    height = 30
    c.setFillColor(LOGIC_TINT)
    c.setStrokeColor(LOGIC)
    c.setLineWidth(0.75)
    c.roundRect(left, bottom, width, height, 3, stroke=1, fill=1)

    c.setFillColor(LOGIC)
    c.setFont(FONT_BOLD, 8.2)
    c.drawString(left + 13, bottom + 17.4, "Reader takeaway")
    c.setFillColor(TEXT)
    c.setFont(FONT, 7.95)
    c.drawString(
        left + 126,
        bottom + 17.4,
        "Aligned features and outputs, paired with distinct data/model/metric choices, make C2S an orthogonal",
    )
    c.drawString(
        left + 126,
        bottom + 8.2,
        "validation of feature-performance patterns rather than a perturbation-level replication experiment.",
    )


def build_pdf(path: Path) -> None:
    c = canvas.Canvas(str(path), pagesize=landscape(letter))
    c.setTitle("Method-to-validation architecture")
    c.setFillColor(colors.white)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    draw_panel_title(c, "A", "Method-to-validation architecture", 40, 570)
    table_bottom = draw_table(c)

    panel_b_y = table_bottom - 25
    draw_panel_title(c, "B", "Elements aligned for comparison versus varied for orthogonality", 40, panel_b_y)
    draw_alignment_panel(c, panel_b_y - 17)
    draw_takeaway(c)

    c.showPage()
    c.save()


if __name__ == "__main__":
    build_pdf(OUT_PDF)
    print(f"Saved {OUT_PDF.resolve()}")
