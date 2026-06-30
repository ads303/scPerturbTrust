from __future__ import annotations

import html
import zipfile
from pathlib import Path

from render_norman_gears_scgpt_overview_block import COLORS, load_summary


ROOT = Path("/Users/adityasriram/Documents/Codex/2026-05-08/files-mentioned-by-the-user-editforgithub")
OUT_DIR = ROOT / "norman_gears_scgpt_overview_outputs"
OUT_PPTX = OUT_DIR / "norman_gears_scgpt_data_overview_editable.pptx"

EMU_PER_IN = 914400
SLIDE_W_IN = 13.333333
SLIDE_H_IN = 7.5
SLIDE_W = int(SLIDE_W_IN * EMU_PER_IN)
SLIDE_H = int(SLIDE_H_IN * EMU_PER_IN)


def emu(inches: float) -> int:
    return int(round(inches * EMU_PER_IN))


def x_norm(x: float) -> int:
    return int(round(x * SLIDE_W))


def y_norm(y: float) -> int:
    return int(round((1 - y) * SLIDE_H))


def rect_box(x: float, y: float, w: float, h: float) -> tuple[int, int, int, int]:
    return x_norm(x), y_norm(y + h), x_norm(w), int(round(h * SLIDE_H))


def srgb(color: str) -> str:
    return color.lstrip("#").upper()


def fill_xml(color: str | None) -> str:
    if color is None:
        return "<a:noFill/>"
    return f'<a:solidFill><a:srgbClr val="{srgb(color)}"/></a:solidFill>'


def line_xml(color: str | None, width_pt: float = 1.0, dash: bool = False) -> str:
    if color is None:
        return '<a:ln><a:noFill/></a:ln>'
    dash_xml = '<a:prstDash val="dash"/>' if dash else ""
    return (
        f'<a:ln w="{int(width_pt * 12700)}">'
        f'<a:solidFill><a:srgbClr val="{srgb(color)}"/></a:solidFill>'
        f"{dash_xml}</a:ln>"
    )


def text_body(text: str, size: float = 11, bold: bool = False, color: str = "#222222", align: str = "ctr") -> str:
    lines = str(text).split("\n")
    paras = []
    for line in lines:
        bold_attr = ' b="1"' if bold else ""
        paras.append(
            "<a:p>"
            f'<a:pPr algn="{align}"/>'
            f'<a:r><a:rPr lang="en-US" sz="{int(size * 100)}"{bold_attr}>'
            f'<a:solidFill><a:srgbClr val="{srgb(color)}"/></a:solidFill>'
            f"</a:rPr><a:t>{html.escape(line)}</a:t></a:r>"
            "</a:p>"
        )
    return (
        '<p:txBody><a:bodyPr anchor="ctr" lIns="45720" tIns="22860" rIns="45720" bIns="22860"/>'
        "<a:lstStyle/>"
        + "".join(paras)
        + "</p:txBody>"
    )


class SlideBuilder:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.shape_id = 2

    def next_id(self) -> int:
        sid = self.shape_id
        self.shape_id += 1
        return sid

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = "#FFFFFF",
        line: str = "#1A1A1A",
        line_pt: float = 1.0,
        text_value: str | None = None,
        font_size: float = 11,
        bold: bool = False,
        text_color: str = "#222222",
        align: str = "ctr",
        dash: bool = False,
        name: str = "Rectangle",
    ) -> None:
        sid = self.next_id()
        x0, y0, cx, cy = rect_box(x, y, w, h)
        tx = text_body(text_value, font_size, bold, text_color, align) if text_value is not None else ""
        self.parts.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="{html.escape(name)} {sid}"/>'
            '<p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{x0}" y="{y0}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f"{fill_xml(fill)}{line_xml(line, line_pt, dash)}</p:spPr>{tx}</p:sp>"
        )

    def textbox(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text_value: str,
        font_size: float = 11,
        bold: bool = False,
        color: str = "#222222",
        align: str = "ctr",
        name: str = "Text",
    ) -> None:
        self.rect(
            x,
            y,
            w,
            h,
            fill=None,
            line=None,
            text_value=text_value,
            font_size=font_size,
            bold=bold,
            text_color=color,
            align=align,
            name=name,
        )

    def arrow(self, x0: float, y0: float, x1: float, y1: float, width_pt: float = 1.25, color: str = "#1A1A1A") -> None:
        sid = self.next_id()
        px0 = x_norm(x0)
        py0 = y_norm(y0)
        px1 = x_norm(x1)
        py1 = y_norm(y1)
        off_x = min(px0, px1)
        off_y = min(py0, py1)
        cx = max(abs(px1 - px0), 1)
        cy = max(abs(py1 - py0), 1)
        flip_h = ' flipH="1"' if px1 < px0 else ""
        flip_v = ' flipV="1"' if py1 < py0 else ""
        self.parts.append(
            f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{sid}" name="Arrow {sid}"/>'
            '<p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f'<p:spPr><a:xfrm{flip_h}{flip_v}><a:off x="{off_x}" y="{off_y}"/>'
            f'<a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="line"><a:avLst/></a:prstGeom>'
            f'<a:ln w="{int(width_pt * 12700)}"><a:solidFill><a:srgbClr val="{srgb(color)}"/>'
            '</a:solidFill><a:headEnd type="triangle"/></a:ln></p:spPr></p:cxnSp>'
        )

    def xml(self) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            "<p:cSld><p:spTree>"
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
            '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            + "".join(self.parts)
            + "</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>"
        )


def add_gene_chip(slide: SlideBuilder, x: float, y: float, label: str, exposure: str) -> float:
    width = max(0.044, 0.008 + len(label) * 0.0068)
    if exposure == "train":
        slide.rect(x, y, width, 0.028, fill=COLORS["blue"], line=COLORS["blue_dark"], line_pt=1.0, text_value=label, font_size=8.5)
    elif exposure == "ctrl":
        slide.rect(x, y, width, 0.028, fill=COLORS["white"], line=COLORS["gray"], line_pt=1.0, text_value=label, font_size=8.5)
    else:
        slide.rect(x, y, width, 0.028, fill=COLORS["white"], line=COLORS["black"], line_pt=1.0, text_value=label, font_size=8.5, dash=True)
    return width


def build_slide() -> str:
    split_df, cat_df, summary = load_summary()
    slide = SlideBuilder()

    # Outer frame and title.
    slide.rect(0.045, 0.075, 0.910, 0.845, fill=COLORS["white"], line=COLORS["black"], line_pt=1.0)
    slide.textbox(0.190, 0.858, 0.620, 0.060, "GEARS-PROCESSED NORMAN PERTURB-SEQ BENCHMARK", font_size=17.5, bold=True)

    source = (0.075, 0.535, 0.315, 0.290)
    split = (0.435, 0.500, 0.240, 0.360)
    model = (0.720, 0.500, 0.205, 0.360)
    examples = (0.075, 0.165, 0.850, 0.210)

    # Perturb-seq data.
    x, y, w, h = source
    slide.rect(x, y, w, h, fill=COLORS["container"], line=COLORS["black"], line_pt=0.9)
    slide.textbox(x + 0.035, y + h - 0.065, w - 0.070, 0.045, "PERTURB-SEQ DATA", font_size=16, bold=True)
    slide.textbox(x + 0.045, y + h - 0.095, w - 0.090, 0.035, "GEARS-processed Norman benchmark", font_size=11.5, color=COLORS["muted"])
    cell = (x + 0.025, y + 0.112, 0.075, 0.070)
    crisp = (x + 0.128, y + 0.112, 0.075, 0.070)
    expr = (x + 0.230, y + 0.112, 0.075, 0.070)
    slide.rect(*cell, fill=COLORS["white"], line=COLORS["black"], text_value="A549 cells", font_size=11)
    slide.rect(*crisp, fill=COLORS["green"], line=COLORS["green_dark"], text_value="CRISPR\nperturbation", font_size=10.5, bold=True)
    slide.rect(*expr, fill=COLORS["white"], line=COLORS["black"], text_value="single-cell\nexpression", font_size=10.5)
    slide.arrow(cell[0] + cell[2], cell[1] + cell[3] / 2, crisp[0], crisp[1] + crisp[3] / 2)
    slide.arrow(crisp[0] + crisp[2], crisp[1] + crisp[3] / 2, expr[0], expr[1] + expr[3] / 2)
    slide.textbox(x + 0.055, y + 0.043, w - 0.110, 0.045, f"{summary['cells']:,} cells   {summary['genes']:,} genes   {summary['conditions']} conditions\ncell type: {summary['cell_type']}", font_size=10.2, color=COLORS["muted"])

    # Condition split.
    x, y, w, h = split
    slide.rect(x, y, w, h, fill=COLORS["container"], line=COLORS["black"], line_pt=0.9)
    slide.textbox(x + 0.020, y + h - 0.060, w - 0.040, 0.045, "CONDITION-LEVEL SPLIT", font_size=16, bold=True)
    slide.textbox(x + 0.045, y + h - 0.090, w - 0.090, 0.030, f"seed {summary['split_seed']} | {summary['conditions']} total conditions", font_size=10.5, color=COLORS["muted"])

    styles = {
        "Train": (COLORS["blue"], COLORS["blue_dark"]),
        "Test": (COLORS["red"], COLORS["red_dark"]),
        "Validation": (COLORS["yellow"], COLORS["yellow_dark"]),
    }
    row_x = x + 0.025
    row_w = w - 0.050
    row_h = 0.074
    y0 = y + h - 0.160
    for i, row in split_df.iterrows():
        yy = y0 - i * 0.096
        fill, edge = styles[row["label"]]
        suffix = f"{int(row['perturbations'])} perturbations + ctrl" if row["includes_ctrl"] else f"{int(row['perturbations'])} held-out perturbations"
        slide.rect(
            row_x,
            yy,
            row_w,
            row_h,
            fill=fill,
            line=edge,
            line_pt=1.0,
            text_value=f"{row['label']}\n{int(row['cells']):,} cells\n{int(row['conditions'])} conditions\n{suffix}",
            font_size=8.2,
            bold=False,
        )

    # scGPT workflow.
    x, y, w, h = model
    slide.rect(x, y, w, h, fill=COLORS["container"], line=COLORS["black"], line_pt=0.9)
    slide.textbox(x + 0.025, y + h - 0.060, w - 0.050, 0.045, "SCGPT WORKFLOW", font_size=16, bold=True)
    slide.textbox(x + 0.015, y + h - 0.092, w - 0.030, 0.030, "train, select, then evaluate by held-out condition", font_size=9.6, color=COLORS["muted"])
    box_w = w - 0.086
    box_h = 0.052
    box_x = x + (w - box_w) / 2
    by0 = y + h - 0.130
    steps = [
        ("Fine-tune scGPT\n(train split)", COLORS["blue"], COLORS["blue_dark"]),
        ("Select checkpoint\n(validation split)", COLORS["yellow"], COLORS["yellow_dark"]),
        ("Predict held-out\nresponses (test split)", COLORS["green"], COLORS["green_dark"]),
    ]
    for i, (label, fill, edge) in enumerate(steps):
        yy = by0 - i * 0.067
        slide.rect(box_x, yy, box_w, box_h, fill=fill, line=edge, line_pt=1.0, text_value=label, font_size=9.6)
        if i < 2:
            slide.arrow(box_x + box_w / 2, yy, box_x + box_w / 2, yy - 0.015)
    slide.arrow(box_x + box_w / 2, by0 - 2 * 0.067, box_x + box_w / 2, y + 0.094)
    slide.rect(x + 0.050, y + 0.035, w - 0.100, 0.048, fill=COLORS["white"], line=COLORS["black"], text_value="Pearson R\npredicted vs observed\nΔ expression", font_size=8.6)

    # Panel-level arrows.
    slide.arrow(source[0] + source[2], source[1] + source[3] / 2, split[0], split[1] + split[3] / 2)
    slide.arrow(split[0] + split[2], split[1] + split[3] / 2, model[0], model[1] + model[3] / 2)

    # Test examples.
    x, y, w, h = examples
    slide.rect(x, y, w, h, fill=COLORS["container2"], line=COLORS["black"], line_pt=0.9)
    slide.textbox(x + 0.200, y + h - 0.060, w - 0.400, 0.045, "TEST-SPLIT CONDITION EXAMPLES", font_size=16, bold=True)
    gap = 0.018
    bx = x + 0.025
    by = y + 0.052
    bw = (w - 0.050 - 3 * gap) / 4
    bh = 0.085
    for i, row in cat_df.iterrows():
        xx = bx + i * (bw + gap)
        slide.rect(xx, by, bw, bh, fill=COLORS["white"], line=COLORS["black"], line_pt=0.9)
        slide.textbox(xx + 0.012, by + bh - 0.030, bw * 0.58, 0.025, row["category"].replace("unseen_single", "Unseen single"), font_size=9.8, bold=True, align="l")
        slide.textbox(xx + bw - 0.045, by + bh - 0.031, 0.035, 0.024, f"n={int(row['n'])}", font_size=9.0)
        chip_x = xx + 0.012
        chip_y = by + 0.016
        for gene, exposure in zip(row["genes"], row["gene_exposure"]):
            chip_x += add_gene_chip(slide, chip_x, chip_y, gene, exposure) + 0.006
        if row["has_ctrl"]:
            add_gene_chip(slide, chip_x, chip_y, "ctrl", "ctrl")

    legend_y = y + 0.024
    slide.textbox(x + 0.027, legend_y - 0.003, 0.080, 0.030, "Gene exposure:", font_size=9.0, bold=True, align="l")
    lx = x + 0.112
    lx += add_gene_chip(slide, lx, legend_y - 0.013, "in train", "train") + 0.018
    lx += add_gene_chip(slide, lx, legend_y - 0.013, "not in train", "not_train") + 0.018
    add_gene_chip(slide, lx, legend_y - 0.013, "ctrl", "ctrl")

    return slide.xml()


def write_pptx(slide_xml: str) -> None:
    files = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
            '<Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
            '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>'
            '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
            "</Types>"
        ),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
            "</Relationships>"
        ),
        "ppt/presentation.xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
            '<p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst>'
            f'<p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}" type="wide"/>'
            '<p:notesSz cx="6858000" cy="9144000"/>'
            "</p:presentation>"
        ),
        "ppt/_rels/presentation.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>'
            "</Relationships>"
        ),
        "ppt/slides/slide1.xml": slide_xml,
        "ppt/slides/_rels/slide1.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
            "</Relationships>"
        ),
        "ppt/slideLayouts/slideLayout1.xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">'
            '<p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/>'
            '<p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/>'
            '<a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            "</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>"
        ),
        "ppt/slideLayouts/_rels/slideLayout1.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
            "</Relationships>"
        ),
        "ppt/slideMasters/slideMaster1.xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/>'
            '<p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/>'
            '<a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            "</p:spTree></p:cSld>"
            '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
            '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
            '<p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>'
        ),
        "ppt/slideMasters/_rels/slideMaster1.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
            "</Relationships>"
        ),
        "ppt/theme/theme1.xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Office Theme">'
            '<a:themeElements><a:clrScheme name="Office">'
            '<a:dk1><a:srgbClr val="000000"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
            '<a:dk2><a:srgbClr val="1F497D"/></a:dk2><a:lt2><a:srgbClr val="EEECE1"/></a:lt2>'
            '<a:accent1><a:srgbClr val="4F81BD"/></a:accent1><a:accent2><a:srgbClr val="C0504D"/></a:accent2>'
            '<a:accent3><a:srgbClr val="9BBB59"/></a:accent3><a:accent4><a:srgbClr val="8064A2"/></a:accent4>'
            '<a:accent5><a:srgbClr val="4BACC6"/></a:accent5><a:accent6><a:srgbClr val="F79646"/></a:accent6>'
            '<a:hlink><a:srgbClr val="0000FF"/></a:hlink><a:folHlink><a:srgbClr val="800080"/></a:folHlink>'
            '</a:clrScheme><a:fontScheme name="Office"><a:majorFont><a:latin typeface="Arial"/></a:majorFont><a:minorFont><a:latin typeface="Arial"/></a:minorFont></a:fontScheme>'
            '<a:fmtScheme name="Office"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
            '<a:gradFill rotWithShape="1"><a:gsLst><a:gs pos="0"><a:schemeClr val="phClr"><a:lumMod val="110000"/><a:satMod val="105000"/><a:tint val="67000"/></a:schemeClr></a:gs><a:gs pos="50000"><a:schemeClr val="phClr"><a:lumMod val="105000"/><a:satMod val="103000"/><a:tint val="73000"/></a:schemeClr></a:gs><a:gs pos="100000"><a:schemeClr val="phClr"><a:lumMod val="105000"/><a:satMod val="109000"/><a:tint val="81000"/></a:schemeClr></a:gs></a:gsLst><a:lin ang="5400000" scaled="0"/></a:gradFill>'
            '<a:gradFill rotWithShape="1"><a:gsLst><a:gs pos="0"><a:schemeClr val="phClr"><a:satMod val="103000"/><a:lumMod val="102000"/><a:tint val="94000"/></a:schemeClr></a:gs><a:gs pos="50000"><a:schemeClr val="phClr"><a:satMod val="110000"/><a:lumMod val="100000"/><a:shade val="100000"/></a:schemeClr></a:gs><a:gs pos="100000"><a:schemeClr val="phClr"><a:lumMod val="99000"/><a:satMod val="120000"/><a:shade val="78000"/></a:schemeClr></a:gs></a:gsLst><a:lin ang="5400000" scaled="0"/></a:gradFill></a:fillStyleLst>'
            '<a:lnStyleLst><a:ln w="6350" cap="flat" cmpd="sng" algn="ctr"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln><a:ln w="12700" cap="flat" cmpd="sng" algn="ctr"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln><a:ln w="19050" cap="flat" cmpd="sng" algn="ctr"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln></a:lnStyleLst>'
            '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
            '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"><a:tint val="95000"/><a:satMod val="170000"/></a:schemeClr></a:solidFill><a:gradFill rotWithShape="1"><a:gsLst><a:gs pos="0"><a:schemeClr val="phClr"><a:tint val="93000"/><a:satMod val="150000"/><a:shade val="98000"/><a:lumMod val="102000"/></a:schemeClr></a:gs><a:gs pos="50000"><a:schemeClr val="phClr"><a:tint val="98000"/><a:satMod val="130000"/><a:shade val="90000"/><a:lumMod val="103000"/></a:schemeClr></a:gs><a:gs pos="100000"><a:schemeClr val="phClr"><a:shade val="63000"/><a:satMod val="120000"/></a:schemeClr></a:gs></a:gsLst><a:lin ang="5400000" scaled="0"/></a:gradFill></a:bgFillStyleLst></a:fmtScheme>'
            '</a:themeElements></a:theme>'
        ),
        "docProps/core.xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            '<dc:title>Norman GEARS scGPT data overview editable</dc:title><dc:creator>Codex</dc:creator>'
            "</cp:coreProperties>"
        ),
        "docProps/app.xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
            'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
            "<Application>Microsoft PowerPoint</Application><PresentationFormat>On-screen Show (16:9)</PresentationFormat><Slides>1</Slides></Properties>"
        ),
    }
    OUT_DIR.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT_PPTX, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in files.items():
            zf.writestr(name, content)


def main() -> None:
    slide_xml = build_slide()
    write_pptx(slide_xml)
    print(f"Saved editable PPTX to {OUT_PPTX}")


if __name__ == "__main__":
    main()
