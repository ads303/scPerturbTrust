from __future__ import annotations

import math
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas


OUT_PDF = Path(__file__).with_name("method_vs_validation_schematic.pdf")


PAGE_W, PAGE_H = landscape(letter)

FONT = "Helvetica"
FONT_BOLD = "Helvetica-Bold"

INK = colors.HexColor("#1F2933")
MUTED = colors.HexColor("#5F6B7A")
GRID = colors.HexColor("#D8DEE8")

PRIMARY = colors.HexColor("#2166AC")
PRIMARY_LIGHT = colors.HexColor("#E8F1FA")
PRIMARY_MID = colors.HexColor("#C6DDEF")

VALIDATION = colors.HexColor("#238B45")
VALIDATION_LIGHT = colors.HexColor("#EAF5ED")
VALIDATION_MID = colors.HexColor("#C8E6D0")

SHARED = colors.HexColor("#564592")
SHARED_LIGHT = colors.HexColor("#F0EDFA")
OUTPUT = colors.HexColor("#D07C2C")
OUTPUT_LIGHT = colors.HexColor("#FFF1E2")


def wrap_lines(text: str, font_name: str, font_size: float, max_width: float) -> list[str]:
    """Wrap text to max_width while honoring explicit newlines."""
    wrapped: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            wrapped.append("")
            continue

        line = words[0]
        for word in words[1:]:
            candidate = f"{line} {word}"
            if stringWidth(candidate, font_name, font_size) <= max_width:
                line = candidate
            else:
                wrapped.append(line)
                line = word
        wrapped.append(line)
    return wrapped


def draw_centered_wrapped(
    c: canvas.Canvas,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    font_name: str = FONT,
    font_size: float = 8.5,
    fill: colors.Color = INK,
    leading: float | None = None,
) -> None:
    leading = leading or font_size * 1.22
    lines = wrap_lines(text, font_name, font_size, w - 18)
    text_h = leading * (len(lines) - 1)
    start_y = y + h / 2 + text_h / 2 - font_size * 0.35

    c.setFillColor(fill)
    c.setFont(font_name, font_size)
    for i, line in enumerate(lines):
        c.drawCentredString(x + w / 2, start_y - i * leading, line)


def draw_box(
    c: canvas.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    stroke: colors.Color,
    fill: colors.Color,
    title_fill: colors.Color | None = None,
    body_size: float = 8.8,
) -> None:
    c.setStrokeColor(stroke)
    c.setFillColor(fill)
    c.setLineWidth(1.1)
    c.roundRect(x, y, w, h, 9, stroke=1, fill=1)

    c.setFillColor(title_fill or stroke)
    c.setFont(FONT_BOLD, 9.4)
    c.drawCentredString(x + w / 2, y + h - 16, title)

    draw_centered_wrapped(
        c,
        body,
        x + 8,
        y + 6,
        w - 16,
        h - 26,
        font_name=FONT,
        font_size=body_size,
        fill=INK,
    )


def draw_header(
    c: canvas.Canvas,
    x: float,
    y: float,
    w: float,
    label: str,
    color: colors.Color,
    light: colors.Color,
) -> None:
    c.setStrokeColor(color)
    c.setFillColor(light)
    c.setLineWidth(1.3)
    c.roundRect(x, y, w, 32, 10, stroke=1, fill=1)
    c.setFillColor(color)
    c.setFont(FONT_BOLD, 11.5)
    c.drawCentredString(x + w / 2, y + 11, label)


def draw_arrow(
    c: canvas.Canvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: colors.Color = MUTED,
    width: float = 1.15,
    head_len: float = 8,
    head_w: float = 4.5,
) -> None:
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)

    angle = math.atan2(y2 - y1, x2 - x1)
    back_x = x2 - head_len * math.cos(angle)
    back_y = y2 - head_len * math.sin(angle)
    left = angle + math.pi / 2
    right = angle - math.pi / 2

    p1 = (x2, y2)
    p2 = (back_x + head_w * math.cos(left), back_y + head_w * math.sin(left))
    p3 = (back_x + head_w * math.cos(right), back_y + head_w * math.sin(right))
    c.line(x1, y1, x2, y2)
    c.saveState()
    path = c.beginPath()
    path.moveTo(*p1)
    path.lineTo(*p2)
    path.lineTo(*p3)
    path.close()
    c.drawPath(path, stroke=0, fill=1)
    c.restoreState()


def draw_badge(c: canvas.Canvas, x: float, y: float, text: str, fill: colors.Color, stroke: colors.Color) -> None:
    w = stringWidth(text, FONT_BOLD, 7.7) + 18
    c.setStrokeColor(stroke)
    c.setFillColor(fill)
    c.roundRect(x, y, w, 18, 8, stroke=1, fill=1)
    c.setFillColor(stroke)
    c.setFont(FONT_BOLD, 7.7)
    c.drawCentredString(x + w / 2, y + 5.2, text)


def build_pdf(path: Path) -> None:
    c = canvas.Canvas(str(path), pagesize=landscape(letter))
    c.setTitle("Method vs Validation Schematic")

    # Background.
    c.setFillColor(colors.white)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    # Title.
    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 17.5)
    c.drawCentredString(
        PAGE_W / 2,
        PAGE_H - 34,
        "Primary Analysis and Orthogonal Validation Converge on Feature-Performance Patterns",
    )
    c.setFont(FONT, 9.7)
    c.setFillColor(MUTED)
    c.drawCentredString(
        PAGE_W / 2,
        PAGE_H - 52,
        "Same interpretability readout; different dataset, model family, and performance metric construction.",
    )

    draw_badge(c, 54, PAGE_H - 72, "Manuscript method", PRIMARY_LIGHT, PRIMARY)
    draw_badge(c, 204, PAGE_H - 72, "Validation method", VALIDATION_LIGHT, VALIDATION)
    draw_badge(c, 354, PAGE_H - 72, "Shared endpoint", OUTPUT_LIGHT, OUTPUT)

    # Lane coordinates.
    left_x, right_x = 50, 432
    lane_w = 310
    box_h = 58
    ys = [430, 355, 280, 205]

    # Lane backgrounds.
    c.setStrokeColor(PRIMARY_MID)
    c.setFillColor(colors.HexColor("#F7FAFD"))
    c.roundRect(left_x - 13, 190, lane_w + 26, 290, 14, stroke=1, fill=1)
    c.setStrokeColor(VALIDATION_MID)
    c.setFillColor(colors.HexColor("#F8FCF9"))
    c.roundRect(right_x - 13, 190, lane_w + 26, 290, 14, stroke=1, fill=1)

    draw_header(c, left_x, 492, lane_w, "Primary manuscript pipeline", PRIMARY, PRIMARY_LIGHT)
    draw_header(c, right_x, 492, lane_w, "Orthogonal validation pipeline", VALIDATION, VALIDATION_LIGHT)

    primary_boxes = [
        (
            "Primary data",
            "Norman Perturb-seq\nGEARS simulation split\nsingle + combo perturbations",
        ),
        (
            "Prediction model",
            "scGPT / scGenePT predicts\nnumeric expression response",
        ),
        (
            "Performance metric",
            "pearson_corr on fixed\nobserved DE20 gene set\n(+ secondary metrics)",
        ),
        (
            "Manuscript outputs",
            "Fig. 2 feature plots\nFig. 3 interactions + SHAP",
        ),
    ]

    validation_boxes = [
        (
            "Validation data",
            "Jurkat Perturb-seq\nGSE264667\nsingle target-gene perturbations",
        ),
        (
            "Generation model",
            "Cell2Sentence prompt:\ncontrol sentence + target\n-> perturbed sentence",
        ),
        (
            "Performance metric",
            "reconstructed expression\nDelta-corr: r_all, r_top20, r_top50",
        ),
        (
            "Validation outputs",
            "feature-level plots\nC2S m1-m2-m3 interactions",
        ),
    ]

    for y, (title, body) in zip(ys, primary_boxes):
        draw_box(c, left_x, y, lane_w, box_h, title, body, PRIMARY, PRIMARY_LIGHT)
    for y, (title, body) in zip(ys, validation_boxes):
        draw_box(c, right_x, y, lane_w, box_h, title, body, VALIDATION, VALIDATION_LIGHT)

    # Within-lane flow arrows.
    for x, color in [(left_x, PRIMARY), (right_x, VALIDATION)]:
        cx = x + lane_w / 2
        for y_top, y_bottom in zip(ys[:-1], ys[1:]):
            draw_arrow(c, cx, y_top, cx, y_bottom + box_h + 7, color=color, width=1.0)

    # Middle comparison label.
    c.setFillColor(MUTED)
    c.setFont(FONT_BOLD, 9.5)
    c.drawCentredString(PAGE_W / 2, 470, "Different routes")
    c.setFont(FONT, 8.2)
    c.drawCentredString(PAGE_W / 2, 456, "model/data/metric construction")

    # Shared layer.
    shared_x, shared_y, shared_w, shared_h = 76, 120, PAGE_W - 152, 58
    draw_box(
        c,
        shared_x,
        shared_y,
        shared_w,
        shared_h,
        "Shared interpretation layer",
        "GO-C compartments | seen/unseen status | STRING connectivity | CollecTRI TF target count | cc richness/diversity",
        SHARED,
        SHARED_LIGHT,
        title_fill=SHARED,
        body_size=9.0,
    )

    # Arrows from both pipelines to shared layer.
    draw_arrow(c, left_x + lane_w / 2, ys[-1] - 2, shared_x + shared_w * 0.30, shared_y + shared_h + 1, PRIMARY)
    draw_arrow(c, right_x + lane_w / 2, ys[-1] - 2, shared_x + shared_w * 0.70, shared_y + shared_h + 1, VALIDATION)

    # Output layer.
    output_y = 38
    output_w = 205
    output_gap = 22
    output_xs = [64, 64 + output_w + output_gap, 64 + 2 * (output_w + output_gap)]
    output_boxes = [
        (
            "Comparable output class",
            "performance-by-feature\nplots and summaries",
        ),
        (
            "Interaction readout",
            "m1 all features -> m2 selected\n-> m3 pairwise interactions",
        ),
        (
            "Manuscript framing",
            "pattern concordance,\nnot one-to-one replication",
        ),
    ]
    for x, (title, body) in zip(output_xs, output_boxes):
        draw_box(c, x, output_y, output_w, 56, title, body, OUTPUT, OUTPUT_LIGHT, body_size=7.9)
        draw_arrow(c, shared_x + shared_w / 2, shared_y, x + output_w / 2, output_y + 56 + 2, OUTPUT, width=0.95)

    # Footnote.
    c.setFillColor(MUTED)
    c.setFont(FONT, 7.6)
    c.drawCentredString(
        PAGE_W / 2,
        16,
        "Suggested caption language: validation asks whether analogous feature-performance patterns appear under a distinct C2S/Jurkat setting.",
    )

    # Outer guide line for the convergent endpoint.
    c.setStrokeColor(GRID)
    c.setLineWidth(0.7)
    c.line(42, 108, PAGE_W - 42, 108)

    c.showPage()
    c.save()


if __name__ == "__main__":
    build_pdf(OUT_PDF)
    print(f"Saved {OUT_PDF.resolve()}")
