from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfgen import canvas


OUT_DIR = Path(__file__).resolve().parent
COMBINED_PDF = OUT_DIR / "perturbseq_system_composition_pie_charts.pdf"
NORMAN_PDF = OUT_DIR / "norman_gears_system_composition_pie_chart.pdf"
JURKAT_PDF = OUT_DIR / "jurkat_c2s_system_composition_pie_chart.pdf"
INPUT_CSV = OUT_DIR / "perturbseq_system_pie_chart_inputs.csv"

PAGE_W, PAGE_H = landscape(letter)
FONT = "Helvetica"
FONT_BOLD = "Helvetica-Bold"

INK = colors.HexColor("#182432")
TEXT = colors.HexColor("#2B3745")
MUTED = colors.HexColor("#657485")
RULE = colors.HexColor("#C7D0DA")

BLUE = colors.HexColor("#2E75A8")
ORANGE = colors.HexColor("#DD8A2D")
GRAY = colors.HexColor("#AAB3BD")
GREEN = colors.HexColor("#2F8C55")
LIGHT_GREEN = colors.HexColor("#82B98D")


@dataclass(frozen=True)
class SliceSpec:
    label: str
    count: int
    color: colors.Color
    extra: str = ""


@dataclass(frozen=True)
class DatasetSpec:
    title: str
    subtitle: str
    total_label: str
    slices: tuple[SliceSpec, ...]
    note: str
    subset_note: str
    source_note: str


NORMAN = DatasetSpec(
    title="Primary perturb-seq system",
    subtitle="Norman et al. / GEARS processed dataset",
    total_label="91,205 cells | 5,045 genes",
    slices=(
        SliceSpec("Single-gene perturbation", 48_407, BLUE, "105 perturbations"),
        SliceSpec("Two-gene perturbation", 35_445, ORANGE, "131 perturbations"),
        SliceSpec("Control", 7_353, GRAY, "control samples"),
    ),
    note=(
        "Primary analysis includes both single- and combinatorial perturbations, "
        "plus matched controls."
    ),
    subset_note=(
        "Analysis subset used: GEARS simulation split, seed 10. Test evaluation used "
        "119 held-out perturbations across 31,946 cells: 39 unseen_single, "
        "10 combo_seen0, 52 combo_seen1, and 18 combo_seen2."
    ),
    source_note=(
        "CZI Virtual Cells / GEARS processed Norman dataset: 48,407 single-gene cells, "
        "35,445 two-gene cells, 7,353 controls."
    ),
)

JURKAT = DatasetSpec(
    title="Orthogonal validation system",
    subtitle="Jurkat GSE264667 processed for C2S validation",
    total_label="257,412 cells | 8,882 genes",
    slices=(
        SliceSpec("Single-target perturbation", 245_670, GREEN, "2,393 targets"),
        SliceSpec("Non-targeting control", 11_742, GRAY, "controls"),
    ),
    note=(
        "C2S validation uses Jurkat single-target perturbations and a 62-target "
        "held-out validation panel."
    ),
    subset_note=(
        "Analysis subset used: C2S split contained 196,781 train, 24,322 validation, "
        "and 24,567 test prompts. Validation generated point-estimate reconstructions "
        "for 62 held-out target genes; 62/62 targets mapped to test prompts, yielding "
        "a 62 x 8,882 reconstructed expression matrix."
    ),
    source_note=(
        "GEO GSE264667 describes Jurkat/HepG2 pooled CRISPR Perturb-seq; processed "
        "Jurkat run log: 257,412 cells, 11,742 non-targeting controls."
    ),
)


def pct(value: int, total: int) -> float:
    return 100.0 * value / total


def draw_text_centered(c: canvas.Canvas, text: str, x: float, y: float, font: str, size: float, color: colors.Color) -> None:
    c.setFont(font, size)
    c.setFillColor(color)
    c.drawCentredString(x, y, text)


def wrap_text(c: canvas.Canvas, text: str, width: float, font: str, size: float) -> list[str]:
    from reportlab.pdfbase.pdfmetrics import stringWidth

    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    line = words[0]
    for word in words[1:]:
        candidate = f"{line} {word}"
        if stringWidth(candidate, font, size) <= width:
            line = candidate
        else:
            lines.append(line)
            line = word
    lines.append(line)
    return lines


def draw_wrapped(c: canvas.Canvas, text: str, x: float, y: float, width: float, font: str, size: float, color: colors.Color) -> float:
    c.setFont(font, size)
    c.setFillColor(color)
    for line in wrap_text(c, text, width, font, size):
        c.drawString(x, y, line)
        y -= size * 1.25
    return y


def draw_legend(c: canvas.Canvas, spec: DatasetSpec, x: float, y_top: float, width: float) -> None:
    total = sum(s.count for s in spec.slices)
    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 8.7)
    c.drawString(x, y_top, "Composition")

    y = y_top - 18
    for s in spec.slices:
        c.setFillColor(s.color)
        c.rect(x, y - 2, 9, 9, stroke=0, fill=1)

        c.setFillColor(TEXT)
        label_x = x + 14
        line_y = y

        c.setFont(FONT_BOLD, 7.9)
        for line in wrap_text(c, s.label, width - 16, FONT_BOLD, 7.9):
            c.drawString(label_x, line_y, line)
            line_y -= 9.2

        c.setFont(FONT, 7.6)
        c.setFillColor(TEXT)
        c.drawString(label_x, line_y, f"{s.count:,} cells ({pct(s.count, total):.1f}%)")
        line_y -= 9.2

        if s.extra:
            c.setFont(FONT, 7.4)
            c.setFillColor(MUTED)
            for line in wrap_text(c, s.extra, width - 16, FONT, 7.4):
                c.drawString(label_x, line_y, line)
                line_y -= 8.6

        y = line_y - 7

    c.setStrokeColor(RULE)
    c.setLineWidth(0.6)
    c.line(x, y + 5, x + width, y + 5)
    draw_wrapped(c, spec.note, x, y - 9, width, FONT, 7.5, MUTED)


def draw_subset_note(c: canvas.Canvas, spec: DatasetSpec, x: float, y: float, width: float, height: float) -> None:
    c.setStrokeColor(RULE)
    c.setFillColor(colors.HexColor("#FAFBFC"))
    c.setLineWidth(0.65)
    c.roundRect(x, y, width, height, 3, stroke=1, fill=1)

    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 7.8)
    c.drawString(x + 9, y + height - 13, "Analysis subset used")
    draw_wrapped(c, spec.subset_note, x + 9, y + height - 25, width - 18, FONT, 6.95, TEXT)


def draw_pie(c: canvas.Canvas, spec: DatasetSpec, cx: float, cy: float, radius: float) -> None:
    total = sum(s.count for s in spec.slices)
    start = 90.0
    bbox = (cx - radius, cy - radius, cx + radius, cy + radius)

    # slices
    angles: list[tuple[SliceSpec, float, float]] = []
    current = start
    for s in spec.slices:
        extent = -360.0 * s.count / total
        c.setFillColor(s.color)
        c.setStrokeColor(colors.white)
        c.setLineWidth(1.4)
        c.wedge(*bbox, current, extent, stroke=1, fill=1)
        angles.append((s, current, extent))
        current += extent

    # center mask for crisper white seams if PDF renderers thicken wedge joins
    c.setStrokeColor(colors.white)
    c.setFillColor(colors.white)
    c.circle(cx, cy, 1.2, stroke=0, fill=1)

    # labels
    for s, a0, extent in angles:
        p = pct(s.count, total)
        mid = math.radians(a0 + extent / 2.0)
        if p >= 7.0:
            lx = cx + math.cos(mid) * radius * 0.58
            ly = cy + math.sin(mid) * radius * 0.58
            c.setFillColor(colors.white if s.color not in (GRAY,) else INK)
            c.setFont(FONT_BOLD, 9.5)
            c.drawCentredString(lx, ly - 3, f"{p:.1f}%")
        else:
            # Small slices get an outside callout.
            edge_x = cx + math.cos(mid) * radius * 0.95
            edge_y = cy + math.sin(mid) * radius * 0.95
            label_x = cx + math.cos(mid) * radius * 1.18
            label_y = cy + math.sin(mid) * radius * 1.18
            c.setStrokeColor(MUTED)
            c.setLineWidth(0.7)
            c.line(edge_x, edge_y, label_x, label_y)
            c.setFillColor(INK)
            c.setFont(FONT_BOLD, 8.5)
            c.drawCentredString(label_x, label_y - 3, f"{p:.1f}%")


def draw_dataset_panel(c: canvas.Canvas, spec: DatasetSpec, x: float, y: float, w: float, h: float) -> None:
    c.setStrokeColor(RULE)
    c.setLineWidth(0.85)
    c.roundRect(x, y, w, h, 4, stroke=1, fill=0)

    draw_text_centered(c, spec.title, x + w / 2, y + h - 28, FONT_BOLD, 12.0, INK)
    draw_text_centered(c, spec.subtitle, x + w / 2, y + h - 44, FONT, 8.4, MUTED)
    draw_text_centered(c, spec.total_label, x + w / 2, y + h - 58, FONT_BOLD, 8.5, MUTED)

    pie_cx = x + w * 0.31
    pie_cy = y + h * 0.48
    draw_pie(c, spec, pie_cx, pie_cy, 84)

    legend_x = x + w * 0.55
    draw_legend(c, spec, legend_x, y + h - 92, w * 0.40)

    draw_subset_note(c, spec, x + 24, y + 64, w - 48, 62)

    c.setFont(FONT, 6.4)
    c.setFillColor(MUTED)
    source_lines = wrap_text(c, spec.source_note, w - 34, FONT, 6.4)
    yy = y + 21 + (len(source_lines) - 1) * 7.2
    for line in source_lines:
        c.drawCentredString(x + w / 2, yy, line)
        yy -= 7.2


def draw_combined(path: Path) -> None:
    c = canvas.Canvas(str(path), pagesize=landscape(letter))
    c.setTitle("Perturb-seq system composition pie charts")

    c.setFillColor(colors.white)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 15.0)
    c.drawString(44, 570, "Perturb-seq systems used for primary analysis and C2S validation")
    c.setFillColor(MUTED)
    c.setFont(FONT, 8.7)
    c.drawString(44, 553, "Cell-count composition by perturbation class; datasets are intentionally different biological systems.")

    margin = 42
    gap = 24
    panel_w = (PAGE_W - 2 * margin - gap) / 2
    panel_h = 462
    y = 58
    draw_dataset_panel(c, NORMAN, margin, y, panel_w, panel_h)
    draw_dataset_panel(c, JURKAT, margin + panel_w + gap, y, panel_w, panel_h)

    c.showPage()
    c.save()


def draw_single(path: Path, spec: DatasetSpec) -> None:
    c = canvas.Canvas(str(path), pagesize=landscape(letter))
    c.setTitle(spec.title)
    c.setFillColor(colors.white)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
    draw_dataset_panel(c, spec, 78, 70, PAGE_W - 156, PAGE_H - 140)
    c.showPage()
    c.save()


def write_inputs_csv(path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "category", "cells", "extra"])
        for dataset, spec in [("Norman_GEARS_primary", NORMAN), ("Jurkat_C2S_validation", JURKAT)]:
            for s in spec.slices:
                writer.writerow([dataset, s.label, s.count, s.extra])
            writer.writerow([dataset, "analysis_subset_note", "", spec.subset_note])


if __name__ == "__main__":
    write_inputs_csv(INPUT_CSV)
    draw_combined(COMBINED_PDF)
    draw_single(NORMAN_PDF, NORMAN)
    draw_single(JURKAT_PDF, JURKAT)
    print(f"Saved {COMBINED_PDF}")
    print(f"Saved {NORMAN_PDF}")
    print(f"Saved {JURKAT_PDF}")
    print(f"Saved {INPUT_CSV}")
