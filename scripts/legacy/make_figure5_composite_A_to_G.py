from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image, ImageChops
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf._page import PageObject
from reportlab.lib import colors
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas

from make_dataset_system_pie_charts import JURKAT, NORMAN, DatasetSpec, draw_pie, pct, wrap_text
from make_feature_distribution_panels_5c_5d import (
    ALL_HUMAN_FEATURES_FILE,
    FEATURES,
    PRIMARY,
    VALIDATION,
    SubsetSummary,
    parse_jurkat_genes,
    parse_primary_genes,
    summarize_subset,
)


BASE_DIR = Path(__file__).resolve().parent
C2S_DIR = Path(
    "/Users/adityasriram/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "Park, HJ's files - C2S_GenAISHAP/results/4_out/4_out"
)

PANEL_E = BASE_DIR / "figure5e_scgpt_c2s_feature_performance_boxplots.pdf"
PANEL_F_PNG = C2S_DIR / "r_all_panel_B_ROC.png"
PANEL_G_PNG = C2S_DIR / "r_all_panel_E_importance.png"
PANEL_TOP_ABCD = BASE_DIR / "figure5_top_A_to_D_uniform.pdf"

OUT_PDF = BASE_DIR / "figure5_composite_A_to_G.pdf"
OUT_PREVIEW = BASE_DIR / "figure5_composite_A_to_G.png"
TMP_DIR = BASE_DIR / "_figure5_composite_build"


# Large single-page figure plate: 17 x 24 in, in PDF points.
PAGE_W = 17 * 72
PAGE_H = 24 * 72
MARGIN = 36
GUTTER = 24

FONT = "Helvetica"
FONT_BOLD = "Helvetica-Bold"
INK = colors.HexColor("#111820")
TEXT = colors.HexColor("#273443")
MUTED = colors.HexColor("#687789")
RULE = colors.HexColor("#C4CED9")
LIGHT_RULE = colors.HexColor("#E8EDF2")
ROW_SHADE = colors.HexColor("#FAFBFD")
PRIMARY_LIGHT = colors.HexColor("#EAF3FB")
VALIDATION_LIGHT = colors.HexColor("#ECF7EF")


def trim_image(src: Path, dst: Path, pad: int = 28) -> None:
    """Trim near-white outer whitespace while preserving labels/titles."""
    img = Image.open(src).convert("RGB")
    bg = Image.new("RGB", img.size, (255, 255, 255))
    diff = ImageChops.difference(img, bg).convert("L")
    mask = diff.point(lambda p: 255 if p > 8 else 0)
    bbox = mask.getbbox()
    if bbox is None:
        img.save(dst)
        return
    left, top, right, bottom = bbox
    left = max(0, left - pad)
    top = max(0, top - pad)
    right = min(img.width, right + pad)
    bottom = min(img.height, bottom + pad)
    img.crop((left, top, right, bottom)).save(dst)


def image_to_pdf(src: Path, dst: Path) -> None:
    img = Image.open(src)
    w, h = img.size
    c = canvas.Canvas(str(dst), pagesize=(w, h))
    c.drawImage(str(src), 0, 0, width=w, height=h, preserveAspectRatio=True, mask="auto")
    c.showPage()
    c.save()


def draw_panel_header(
    c: canvas.Canvas,
    label: str,
    title: str,
    subtitle: str,
    x: float,
    y: float,
    w: float,
    h: float,
    accent: colors.Color,
) -> tuple[float, float, float, float]:
    c.setStrokeColor(RULE)
    c.setLineWidth(0.75)
    c.roundRect(x, y, w, h, 4, stroke=1, fill=0)

    header_h = 44
    c.setFillColor(accent)
    c.roundRect(x, y + h - header_h, w, header_h, 4, stroke=0, fill=1)
    c.setFillColor(accent)
    c.rect(x, y + h - header_h, w, header_h - 4, stroke=0, fill=1)

    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 13)
    c.drawString(x + 10, y + h - 25, label)
    c.setFont(FONT_BOLD, 8.7)
    c.drawString(x + 32, y + h - 20, title)
    c.setFillColor(MUTED)
    c.setFont(FONT, 6.5)
    c.drawString(x + 32, y + h - 32, subtitle)
    return x + 10, y + 10, w - 20, h - header_h - 18


def draw_compact_legend(c: canvas.Canvas, spec: DatasetSpec, x: float, y: float, width: float) -> None:
    total = sum(s.count for s in spec.slices)
    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 6.5)
    c.drawString(x, y, "Composition")
    yy = y - 13
    for s in spec.slices:
        c.setFillColor(s.color)
        c.rect(x, yy - 3, 7, 7, stroke=0, fill=1)
        c.setFillColor(TEXT)
        c.setFont(FONT_BOLD, 6.0)
        for line in wrap_text(c, s.label, width - 12, FONT_BOLD, 6.0)[:2]:
            c.drawString(x + 11, yy, line)
            yy -= 7.3
        c.setFont(FONT, 5.8)
        c.drawString(x + 11, yy, f"{s.count:,} cells ({pct(s.count, total):.1f}%)")
        yy -= 9.2


def draw_small_note(c: canvas.Canvas, title: str, body: str, x: float, y: float, w: float, h: float) -> None:
    c.setStrokeColor(RULE)
    c.setFillColor(colors.HexColor("#FAFBFC"))
    c.setLineWidth(0.5)
    c.roundRect(x, y, w, h, 3, stroke=1, fill=1)
    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 5.9)
    c.drawString(x + 7, y + h - 11, title)
    c.setFillColor(TEXT)
    c.setFont(FONT, 5.4)
    yy = y + h - 20
    for line in simpleSplit(body, FONT, 5.4, w - 14)[:5]:
        c.drawString(x + 7, yy, line)
        yy -= 6.5


def draw_dataset_top_panel(
    c: canvas.Canvas,
    label: str,
    spec: DatasetSpec,
    panel_title: str,
    x: float,
    y: float,
    w: float,
    h: float,
    accent: colors.Color,
    subset_note: str,
) -> None:
    _, content_y, _, content_h = draw_panel_header(
        c,
        label,
        panel_title,
        f"{spec.subtitle}; {spec.total_label}",
        x,
        y,
        w,
        h,
        accent,
    )
    pie_cx = x + w * 0.33
    pie_cy = y + content_h * 0.55
    draw_pie(c, spec, pie_cx, pie_cy, 53)
    draw_compact_legend(c, spec, x + w * 0.57, y + h - 72, w * 0.37)
    draw_small_note(c, "Analysis subset", subset_note, x + 12, y + 14, w - 24, 48)


def draw_distribution_top_panel(
    c: canvas.Canvas,
    label: str,
    title: str,
    subtitle: str,
    summary: SubsetSummary,
    x: float,
    y: float,
    w: float,
    h: float,
    accent: colors.Color,
) -> None:
    draw_panel_header(c, label, title, subtitle, x, y, w, h, accent)

    label_x = x + 10
    plot_left = x + 112
    plot_right = x + w - 46
    value_x = x + w - 10
    top = y + h - 67
    row_h = 16.0
    max_count = max(int(r["n_genes_with_feature"]) for r in summary.rows) or 1

    c.setStrokeColor(LIGHT_RULE)
    c.setLineWidth(0.45)
    c.line(plot_left, y + 42, plot_left, top + 8)

    for i, row in enumerate(summary.rows):
        yy = top - i * row_h
        if i % 2 == 0:
            c.setFillColor(ROW_SHADE)
            c.rect(x + 7, yy - 10, w - 14, row_h, stroke=0, fill=1)

        c.setFillColor(TEXT)
        c.setFont(FONT, 5.65)
        c.drawString(label_x, yy - 2.8, str(row["feature_label"]))

        count = int(row["n_genes_with_feature"])
        pct_value = float(row["pct_subset_genes"])
        bar_w = (plot_right - plot_left) * count / max_count
        c.setFillColor(summary.color)
        c.roundRect(plot_left, yy - 6.0, bar_w, 6.2, 1.3, stroke=0, fill=1)

        c.setFillColor(TEXT)
        c.setFont(FONT_BOLD, 5.3)
        c.drawRightString(value_x, yy - 2.8, f"{count}/{len(summary.genes)} ({pct_value:.0f}%)")

    if summary.manual_feature_overrides:
        c.setFillColor(MUTED)
        c.setFont(FONT, 5.2)
        c.drawString(x + 10, y + 17, "RHOXF2BB included in Other component / complex")


def make_top_abcd_panel() -> None:
    page_w = PAGE_W - 2 * MARGIN
    page_h = 365
    c = canvas.Canvas(str(PANEL_TOP_ABCD), pagesize=(page_w, page_h))
    c.setFillColor(colors.white)
    c.rect(0, 0, page_w, page_h, stroke=0, fill=1)

    feature_matrix = pd.read_csv(ALL_HUMAN_FEATURES_FILE)
    primary_summary = summarize_subset(
        "Primary A549/scGPT subset",
        "69 perturbation target genes",
        parse_primary_genes(),
        feature_matrix,
        PRIMARY,
        PRIMARY_LIGHT,
        manual_feature_overrides={"RHOXF2BB": ["is_other_component_or_complex"]},
    )
    jurkat_summary = summarize_subset(
        "Jurkat C2S validation subset",
        "62 held-out target genes",
        parse_jurkat_genes(),
        feature_matrix,
        VALIDATION,
        VALIDATION_LIGHT,
    )

    panel_gap = 15
    panel_w = (page_w - 3 * panel_gap) / 4
    panel_h = page_h - 4
    panel_y = 2
    xs = [0, panel_w + panel_gap, 2 * (panel_w + panel_gap), 3 * (panel_w + panel_gap)]

    draw_dataset_top_panel(
        c,
        "A",
        NORMAN,
        "Primary perturb-seq data",
        xs[0],
        panel_y,
        panel_w,
        panel_h,
        PRIMARY_LIGHT,
        "GEARS simulation split, seed 10; 119 held-out perturbations: 39 unseen single, 10 seen0, 52 seen1, 18 seen2.",
    )
    draw_dataset_top_panel(
        c,
        "B",
        JURKAT,
        "C2S validation data",
        xs[1],
        panel_y,
        panel_w,
        panel_h,
        VALIDATION_LIGHT,
        "C2S validation used 62 held-out single-target genes with point-estimate reconstructions.",
    )
    draw_distribution_top_panel(
        c,
        "C",
        "Primary target-gene features",
        "69 perturbation target genes",
        primary_summary,
        xs[2],
        panel_y,
        panel_w,
        panel_h,
        PRIMARY_LIGHT,
    )
    draw_distribution_top_panel(
        c,
        "D",
        "C2S target-gene features",
        "62 held-out target genes",
        jurkat_summary,
        xs[3],
        panel_y,
        panel_w,
        panel_h,
        VALIDATION_LIGHT,
    )

    c.showPage()
    c.save()


def source_page(path: Path):
    return PdfReader(str(path)).pages[0]


def place_page(
    target: PageObject,
    source_path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
) -> tuple[float, float, float, float]:
    src = source_page(source_path)
    src_w = float(src.mediabox.width)
    src_h = float(src.mediabox.height)
    scale = min(w / src_w, h / src_h)
    draw_w = src_w * scale
    draw_h = src_h * scale
    draw_x = x + (w - draw_w) / 2
    draw_y = y + (h - draw_h) / 2
    transform = Transformation().scale(scale).translate(draw_x, draw_y)
    target.merge_transformed_page(src, transform)
    return draw_x, draw_y, draw_w, draw_h


def make_label_overlay(
    labels: list[tuple[str, float, float]],
    rects: list[tuple[float, float, float, float]] | None = None,
) -> Path:
    overlay = TMP_DIR / "panel_labels_overlay.pdf"
    c = canvas.Canvas(str(overlay), pagesize=(PAGE_W, PAGE_H))

    if rects:
        c.setStrokeColor(colors.HexColor("#D5DCE3"))
        c.setLineWidth(0.6)
        for x, y, w, h in rects:
            c.rect(x, y, w, h, stroke=1, fill=0)

    c.setFillColor(colors.HexColor("#111820"))
    c.setFont("Helvetica-Bold", 20)
    for text, x, y in labels:
        c.drawString(x, y, text)
    c.showPage()
    c.save()
    return overlay


def make_white_background() -> Path:
    background = TMP_DIR / "white_background.pdf"
    c = canvas.Canvas(str(background), pagesize=(PAGE_W, PAGE_H))
    c.setFillColor(colors.white)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
    c.showPage()
    c.save()
    return background


def build_composite() -> None:
    TMP_DIR.mkdir(exist_ok=True)
    make_top_abcd_panel()

    f_trimmed = TMP_DIR / "panel_F_ROC_trimmed.png"
    g_trimmed = TMP_DIR / "panel_G_importance_trimmed.png"
    f_pdf = TMP_DIR / "panel_F_ROC.pdf"
    g_pdf = TMP_DIR / "panel_G_importance.pdf"
    trim_image(PANEL_F_PNG, f_trimmed)
    trim_image(PANEL_G_PNG, g_trimmed)
    image_to_pdf(f_trimmed, f_pdf)
    image_to_pdf(g_trimmed, g_pdf)

    background_pdf = make_white_background()
    page = source_page(background_pdf)

    content_w = PAGE_W - 2 * MARGIN

    # Row 1: A-D are redrawn as equally sized panels.
    row1_h = 365
    row1_y = PAGE_H - MARGIN - row1_h
    top_rect = place_page(page, PANEL_TOP_ABCD, MARGIN, row1_y, content_w, row1_h)

    # Row 2: E spans the full page width.
    row2_h = 745
    row2_y = row1_y - 16 - row2_h
    e_rect = place_page(page, PANEL_E, MARGIN, row2_y, content_w, row2_h)

    # Row 3: F and G, with F slightly narrower and G wider because of label lengths.
    row3_h = row2_y - 18 - MARGIN
    row3_y = MARGIN
    f_w = 500
    g_w = content_w - f_w - GUTTER
    f_rect = place_page(page, f_pdf, MARGIN, row3_y, f_w, row3_h)
    g_rect = place_page(page, g_pdf, MARGIN + f_w + GUTTER, row3_y, g_w, row3_h)

    labels = []
    # A-D and E already have labels in their source panels. Add F/G.
    fx, fy, fw, fh = f_rect
    gx, gy, gw, gh = g_rect
    labels.append(("F", fx - 8, fy + fh - 16))
    labels.append(("G", gx - 8, gy + gh - 16))

    overlay = make_label_overlay(labels)
    page.merge_page(source_page(overlay))

    writer = PdfWriter()
    writer.add_page(page)
    with OUT_PDF.open("wb") as f:
        writer.write(f)

    print(f"Saved {OUT_PDF}")


if __name__ == "__main__":
    build_composite()
