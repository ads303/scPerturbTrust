from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas


OUT_PDF = Path(__file__).with_name("method_validation_comparison_manuscript.pdf")

PAGE_W, PAGE_H = landscape(letter)
FONT = "Helvetica"
FONT_BOLD = "Helvetica-Bold"
FONT_ITALIC = "Helvetica-Oblique"

INK = colors.HexColor("#17212B")
TEXT = colors.HexColor("#2F3A45")
MUTED = colors.HexColor("#65717E")
RULE = colors.HexColor("#BFC7D1")
LIGHT_RULE = colors.HexColor("#E5E9EF")

PRIMARY = colors.HexColor("#1F5D99")
PRIMARY_LIGHT = colors.HexColor("#EFF6FC")
VALIDATION = colors.HexColor("#237A45")
VALIDATION_LIGHT = colors.HexColor("#F0F8F2")
SHARED = colors.HexColor("#8A5A16")
SHARED_LIGHT = colors.HexColor("#FFF7EA")
GRAY_LIGHT = colors.HexColor("#F7F9FB")


def wrap_lines(text: str, font_name: str, font_size: float, max_width: float) -> list[str]:
    out: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            out.append("")
            continue
        line = words[0]
        for word in words[1:]:
            candidate = f"{line} {word}"
            if stringWidth(candidate, font_name, font_size) <= max_width:
                line = candidate
            else:
                out.append(line)
                line = word
        out.append(line)
    return out


def draw_wrapped(
    c: canvas.Canvas,
    text: str,
    x: float,
    y_top: float,
    max_width: float,
    font_name: str = FONT,
    font_size: float = 7.8,
    leading: float | None = None,
    fill: colors.Color = TEXT,
) -> float:
    """Draw wrapped text from y_top downward. Returns the final y baseline."""
    leading = leading or font_size * 1.22
    lines = wrap_lines(text, font_name, font_size, max_width)
    c.setFillColor(fill)
    c.setFont(font_name, font_size)
    y = y_top
    for line in lines:
        c.drawString(x, y, line)
        y -= leading
    return y


def draw_panel_label(c: canvas.Canvas, label: str, title: str, x: float, y: float) -> None:
    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 10.6)
    c.drawString(x, y, label)
    c.setFont(FONT_BOLD, 10.2)
    c.drawString(x + 22, y, title)


def draw_header_cell(
    c: canvas.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    fill: colors.Color,
    stroke: colors.Color,
) -> None:
    c.setFillColor(fill)
    c.setStrokeColor(stroke)
    c.setLineWidth(0.8)
    c.rect(x, y, w, h, stroke=1, fill=1)
    c.setFillColor(stroke)
    c.setFont(FONT_BOLD, 8.5)
    c.drawCentredString(x + w / 2, y + h / 2 - 3, label)


def draw_small_label(
    c: canvas.Canvas,
    text: str,
    x: float,
    y: float,
    fill: colors.Color,
    stroke: colors.Color,
) -> None:
    w = stringWidth(text, FONT_BOLD, 7.4) + 16
    c.setFillColor(fill)
    c.setStrokeColor(stroke)
    c.setLineWidth(0.7)
    c.roundRect(x, y, w, 17, 5, stroke=1, fill=1)
    c.setFillColor(stroke)
    c.setFont(FONT_BOLD, 7.4)
    c.drawCentredString(x + w / 2, y + 5, text)


def draw_arrow(c: canvas.Canvas, x1: float, y1: float, x2: float, y2: float, color: colors.Color) -> None:
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(0.9)
    c.line(x1, y1, x2, y2)
    # triangular arrowhead, small and formal
    if y2 < y1:
        pts = [(x2, y2), (x2 - 3.5, y2 + 7), (x2 + 3.5, y2 + 7)]
    elif y2 > y1:
        pts = [(x2, y2), (x2 - 3.5, y2 - 7), (x2 + 3.5, y2 - 7)]
    else:
        pts = [(x2, y2), (x2 - 7, y2 - 3.5), (x2 - 7, y2 + 3.5)]
    path = c.beginPath()
    path.moveTo(*pts[0])
    path.lineTo(*pts[1])
    path.lineTo(*pts[2])
    path.close()
    c.drawPath(path, stroke=0, fill=1)


def draw_table(c: canvas.Canvas) -> None:
    x0 = 42
    top = 493
    header_h = 24
    row_h = 48
    cols = [76, 214, 214, 204]
    xs = [x0]
    for w in cols[:-1]:
        xs.append(xs[-1] + w)
    table_w = sum(cols)

    headers = [
        ("Stage", GRAY_LIGHT, MUTED),
        ("Primary manuscript analysis", PRIMARY_LIGHT, PRIMARY),
        ("C2S validation analysis", VALIDATION_LIGHT, VALIDATION),
        ("Why this supports validation", SHARED_LIGHT, SHARED),
    ]
    for x, w, (label, fill, stroke) in zip(xs, cols, headers):
        draw_header_cell(c, x, top, w, header_h, label, fill, stroke)

    rows = [
        (
            "Data",
            "Norman Perturb-seq; GEARS simulation split; held-out single and combinatorial perturbations.",
            "Jurkat Perturb-seq (GSE264667); held-out single target-gene perturbations selected for GO-C coverage.",
            "Independent biological system and perturbation panel test whether the pattern is portable.",
        ),
        (
            "Predictor",
            "scGPT/scGenePT-style model produces a numeric predicted expression response for each perturbation.",
            "Cell2Sentence generates a perturbed gene sentence from a control cell sentence and target gene, then reconstructs expression.",
            "Different model modality reduces the chance that any pattern is an artifact of one predictor family.",
        ),
        (
            "Performance score",
            "Per-perturbation pearson_corr from predicted vs observed delta expression on a fixed observed DE20 gene set.",
            "Per-target delta-correlation after reconstruction: r_all, r_top20, and r_top50 over available/top-changing genes.",
            "Both create one performance outcome per perturbation, while metric construction remains intentionally distinct.",
        ),
        (
            "Feature map",
            "GO-C compartments, seen/unseen and combo categories, STRING connectivity, CollecTRI TF target counts, cc richness/diversity.",
            "Matched GO-C compartments, C2S train-seen/unseen status, STRING degree, CollecTRI TF target count, cc richness/diversity.",
            "The interpretability vocabulary is largely shared, making feature-performance patterns comparable.",
        ),
        (
            "Statistical readout",
            "Fig. 2 summaries and Fig. 3 feature correlation, m1/m2/m3 interaction modeling, Fig. 3B, and SHAP interactions.",
            "Feature-level C2S box/scatter plots, heatmap, and m1/m2/m3 interaction modeling on C2S performance scores.",
            "Concordance is assessed at the level of feature associations and interactions, not exact numeric replication.",
        ),
    ]

    y = top - row_h
    c.setStrokeColor(RULE)
    c.setLineWidth(0.75)
    c.rect(x0, y - row_h * (len(rows) - 1), table_w, row_h * len(rows), stroke=1, fill=0)

    for i, row in enumerate(rows):
        if i % 2 == 0:
            c.setFillColor(colors.HexColor("#FBFCFE"))
            c.rect(x0, y, table_w, row_h, stroke=0, fill=1)
        c.setStrokeColor(LIGHT_RULE)
        c.line(x0, y, x0 + table_w, y)
        for x in xs[1:]:
            c.line(x, y, x, y + row_h)

        stage, primary, validation, rationale = row
        c.setFillColor(INK)
        c.setFont(FONT_BOLD, 8.2)
        c.drawString(xs[0] + 8, y + row_h - 18, stage)
        draw_wrapped(c, primary, xs[1] + 8, y + row_h - 14, cols[1] - 16, fill=TEXT, font_size=7.4)
        draw_wrapped(c, validation, xs[2] + 8, y + row_h - 14, cols[2] - 16, fill=TEXT, font_size=7.4)
        draw_wrapped(c, rationale, xs[3] + 8, y + row_h - 14, cols[3] - 16, fill=TEXT, font_size=7.4)
        y -= row_h

    c.setStrokeColor(RULE)
    c.setLineWidth(0.75)
    for x in xs[1:]:
        c.line(x, top - row_h * len(rows), x, top + header_h)
    c.line(x0, top - row_h * len(rows), x0 + table_w, top - row_h * len(rows))


def draw_alignment_panel(c: canvas.Canvas) -> None:
    x0 = 42
    y0 = 80
    w = PAGE_W - 84
    h = 138

    c.setStrokeColor(RULE)
    c.setFillColor(colors.white)
    c.setLineWidth(0.8)
    c.rect(x0, y0, w, h, stroke=1, fill=1)

    mid = x0 + w / 2
    c.setStrokeColor(LIGHT_RULE)
    c.line(mid, y0 + 22, mid, y0 + h - 16)

    c.setFillColor(PRIMARY)
    c.setFont(FONT_BOLD, 9.2)
    c.drawString(x0 + 16, y0 + h - 25, "Matched by design")
    c.setFillColor(VALIDATION)
    c.drawString(mid + 16, y0 + h - 25, "Orthogonal by design")

    matched = [
        "Unit of analysis: one performance score per perturbation/target.",
        "Shared feature families: GO-C, STRING, CollecTRI, cc richness/diversity.",
        "Comparable outputs: feature-level distributions, scatter plots, and interaction models.",
        "Same interpretive question: which biological/network features predict model performance?",
    ]
    distinct = [
        "Dataset and cell context: Norman versus Jurkat.",
        "Model family: direct expression predictor versus generative C2S reconstruction.",
        "Perturbation design: held-out single/combo perturbations versus selected single-target panel.",
        "Metric construction: fixed DE20 Pearson versus C2S delta-correlations over available/top genes.",
    ]

    def draw_bullets(items: list[str], x: float, y: float, max_width: float, color: colors.Color) -> None:
        c.setFont(FONT, 7.7)
        c.setFillColor(TEXT)
        yy = y
        for item in items:
            c.setFillColor(color)
            c.circle(x, yy + 3, 1.6, stroke=0, fill=1)
            yy = draw_wrapped(c, item, x + 9, yy + 6, max_width - 12, font_size=7.7, fill=TEXT)
            yy -= 4.0

    draw_bullets(matched, x0 + 18, y0 + h - 44, w / 2 - 42, PRIMARY)
    draw_bullets(distinct, mid + 18, y0 + h - 44, w / 2 - 42, VALIDATION)


def draw_interpretation_panel(c: canvas.Canvas) -> None:
    x0 = 72
    y0 = 32
    w = PAGE_W - 144
    h = 32
    c.setFillColor(SHARED_LIGHT)
    c.setStrokeColor(SHARED)
    c.setLineWidth(0.8)
    c.roundRect(x0, y0, w, h, 4, stroke=1, fill=1)
    c.setFillColor(SHARED)
    c.setFont(FONT_BOLD, 8.3)
    c.drawString(x0 + 14, y0 + 18, "Reader takeaway")
    c.setFillColor(TEXT)
    c.setFont(FONT, 7.9)
    c.drawString(
        x0 + 112,
        y0 + 18,
        "The C2S analysis is an orthogonal validation of the feature-performance pattern,",
    )
    c.drawString(
        x0 + 112,
        y0 + 8,
        "not a claim that the two pipelines should return identical perturbation-level scores.",
    )


def build_pdf(path: Path) -> None:
    c = canvas.Canvas(str(path), pagesize=landscape(letter))
    c.setTitle("Method and C2S Validation Comparison")

    c.setFillColor(colors.white)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    # Title block.
    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 15.4)
    c.drawString(42, 570, "Method-to-validation map for perturbation prediction interpretability")
    c.setFillColor(MUTED)
    c.setFont(FONT, 8.6)
    c.drawString(
        42,
        553,
        "The validation preserves the interpretability question and output class while changing dataset, model family, and score construction.",
    )
    draw_small_label(c, "primary manuscript", 42, 525, PRIMARY_LIGHT, PRIMARY)
    draw_small_label(c, "orthogonal C2S validation", 164, 525, VALIDATION_LIGHT, VALIDATION)
    draw_small_label(c, "shared interpretability endpoint", 322, 525, SHARED_LIGHT, SHARED)

    draw_panel_label(c, "A", "Analytical architecture and comparability", 42, 510)
    draw_table(c)

    draw_panel_label(c, "B", "What is matched versus intentionally different", 42, 234)
    draw_alignment_panel(c)
    draw_interpretation_panel(c)

    # Light figure border, inset and intentionally unobtrusive.
    c.setStrokeColor(colors.HexColor("#EEF1F5"))
    c.setLineWidth(0.7)
    c.rect(28, 24, PAGE_W - 56, PAGE_H - 50, stroke=1, fill=0)

    c.showPage()
    c.save()


if __name__ == "__main__":
    build_pdf(OUT_PDF)
    print(f"Saved {OUT_PDF.resolve()}")
