from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas


BASE_DIR = Path(__file__).resolve().parent
AIM3_DIR = Path("/Users/adityasriram/Documents/AIM3")
FEATURES_FILE = AIM3_DIR / "perturbations+features_scgpt.csv"
ALL_HUMAN_FEATURES_FILE = AIM3_DIR / "all_human_genes_binary_feature_matrix.csv"
JURKAT_LOG = Path("/Users/adityasriram/Downloads/2_reselectGenes_pointEst_top200_PerturbGen_slurm1756189.out")

OUT_PDF = BASE_DIR / "figure5c_5d_query_feature_gene_distributions.pdf"
OUT_CSV = BASE_DIR / "figure5c_5d_query_feature_gene_distributions.csv"

PAGE_W, PAGE_H = landscape(letter)
FONT = "Helvetica"
FONT_BOLD = "Helvetica-Bold"

INK = colors.HexColor("#1B2633")
TEXT = colors.HexColor("#273443")
MUTED = colors.HexColor("#687789")
RULE = colors.HexColor("#C4CED9")
LIGHT_RULE = colors.HexColor("#E7ECF1")
PRIMARY = colors.HexColor("#2E75A8")
PRIMARY_LIGHT = colors.HexColor("#EAF3FB")
VALIDATION = colors.HexColor("#2F8C55")
VALIDATION_LIGHT = colors.HexColor("#ECF7EF")


FEATURES = [
    ("cc_rich", "CC rich"),
    ("cc_compartment_diverse", "Compartment diverse"),
    ("is_mitochondrial", "Mitochondrial"),
    ("is_nucleus_chromatin", "Nucleus / chromatin"),
    ("is_nucleolus_nuclear_body", "Nucleolus / nuclear body"),
    ("is_rnp_translation_complex", "RNP / translation"),
    ("is_cytosol_cytoplasm", "Cytosol / cytoplasm"),
    ("is_cytoskeleton_centrosome", "Cytoskeleton / centrosome"),
    ("is_plasma_membrane_surface", "Plasma membrane / surface"),
    ("is_endomembrane_vesicle", "Endomembrane / vesicle"),
    ("is_extracellular_matrix", "Extracellular matrix"),
    ("is_other_component_or_complex", "Other component / complex"),
]


@dataclass(frozen=True)
class SubsetSummary:
    name: str
    subtitle: str
    color: colors.Color
    light: colors.Color
    genes: list[str]
    mapped_genes: list[str]
    missing_genes: list[str]
    manual_feature_overrides: dict[str, list[str]]
    rows: list[dict[str, object]]


def parse_primary_genes() -> list[str]:
    df = pd.read_csv(FEATURES_FILE)
    genes = {
        part.strip()
        for pert in df["perturbation"].astype(str)
        for part in pert.split("+")
        if part.strip() and part.strip().lower() != "ctrl"
    }
    return sorted(genes)


def parse_jurkat_genes() -> list[str]:
    text = JURKAT_LOG.read_text(errors="ignore")
    genes = []
    for match in re.finditer(r"\[\s*\d+/62\]\s+([A-Za-z0-9_.-]+):\s+sample_id=", text):
        genes.append(match.group(1))
    if len(genes) != 62:
        raise ValueError(f"Expected 62 Jurkat validation genes from log, found {len(genes)}")
    return genes


def summarize_subset(
    name: str,
    subtitle: str,
    genes: list[str],
    feature_matrix: pd.DataFrame,
    color: colors.Color,
    light: colors.Color,
    manual_feature_overrides: dict[str, list[str]] | None = None,
) -> SubsetSummary:
    mat = feature_matrix.copy()
    mat["gene_upper"] = mat["gene"].astype(str).str.upper()
    wanted = {g.upper(): g for g in genes}
    overrides = {g.upper(): feats for g, feats in (manual_feature_overrides or {}).items()}

    sub = mat[mat["gene_upper"].isin(wanted)].drop_duplicates("gene_upper")
    mapped_upper = set(sub["gene_upper"])
    missing = [wanted[g] for g in wanted if g not in mapped_upper and g not in overrides]
    mapped = [wanted[g] for g in mapped_upper]

    denom = len(genes)
    rows: list[dict[str, object]] = []
    for feature, label in FEATURES:
        matrix_count = int(pd.to_numeric(sub[feature], errors="coerce").fillna(0).astype(int).sum())
        override_count = sum(1 for feats in overrides.values() if feature in feats)
        count = matrix_count + override_count
        rows.append(
            {
                "subset": name,
                "feature": feature,
                "feature_label": label,
                "n_genes_with_feature": count,
                "n_subset_genes": denom,
                "pct_subset_genes": 100.0 * count / denom if denom else 0.0,
                "n_mapped_genes": len(mapped),
                "n_missing_genes": len(missing),
                "missing_genes": ";".join(missing),
                "n_manual_feature_overrides": len(overrides),
                "manual_feature_overrides": ";".join(
                    f"{wanted.get(g, g)}:{','.join(feats)}" for g, feats in sorted(overrides.items())
                ),
            }
        )

    return SubsetSummary(
        name=name,
        subtitle=subtitle,
        color=color,
        light=light,
        genes=genes,
        mapped_genes=sorted(mapped),
        missing_genes=missing,
        manual_feature_overrides={
            wanted.get(g, g): feats for g, feats in sorted(overrides.items())
        },
        rows=rows,
    )


def write_csv(summaries: list[SubsetSummary]) -> None:
    fieldnames = [
        "subset",
        "feature",
        "feature_label",
        "n_genes_with_feature",
        "n_subset_genes",
        "pct_subset_genes",
        "n_mapped_genes",
        "n_missing_genes",
        "missing_genes",
        "n_manual_feature_overrides",
        "manual_feature_overrides",
    ]
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerows(summary.rows)


def draw_panel_title(c: canvas.Canvas, label: str, title: str, x: float, y: float) -> None:
    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 13)
    c.drawString(x, y, label)
    c.setFont(FONT_BOLD, 11.6)
    c.drawString(x + 24, y, title)


def draw_feature_panel(c: canvas.Canvas, summary: SubsetSummary, label: str, x: float, y: float, w: float, h: float) -> None:
    c.setStrokeColor(RULE)
    c.setLineWidth(0.85)
    c.roundRect(x, y, w, h, 4, stroke=1, fill=0)

    header_h = 48
    c.setFillColor(summary.light)
    c.rect(x, y + h - header_h, w, header_h, stroke=0, fill=1)
    draw_panel_title(c, label, summary.name, x + 14, y + h - 22)
    c.setFillColor(MUTED)
    c.setFont(FONT, 7.8)
    c.drawString(x + 38, y + h - 36, summary.subtitle)

    plot_left = x + 156
    label_x = x + 14
    plot_right = x + w - 78
    value_x = x + w - 14
    top = y + h - 76
    row_h = 22.0
    max_count = max(int(r["n_genes_with_feature"]) for r in summary.rows) or 1

    c.setStrokeColor(LIGHT_RULE)
    c.setLineWidth(0.55)
    c.line(plot_left, y + 30, plot_left, top + 10)

    for i, row in enumerate(summary.rows):
        yy = top - i * row_h
        if i % 2 == 0:
            c.setFillColor(colors.HexColor("#FAFBFD"))
            c.rect(x + 8, yy - 14, w - 16, row_h, stroke=0, fill=1)

        c.setFillColor(TEXT)
        c.setFont(FONT, 7.7)
        c.drawString(label_x, yy - 4, str(row["feature_label"]))

        count = int(row["n_genes_with_feature"])
        pct = float(row["pct_subset_genes"])
        bar_w = (plot_right - plot_left) * count / max_count
        c.setFillColor(summary.color)
        c.roundRect(plot_left, yy - 10, bar_w, 8.6, 2, stroke=0, fill=1)

        c.setFillColor(TEXT)
        c.setFont(FONT_BOLD, 7.25)
        c.drawRightString(value_x, yy - 4, f"{count}/{len(summary.genes)} ({pct:.0f}%)")

    if summary.manual_feature_overrides:
        override_text = "; ".join(
            f"{gene} included in {', '.join(dict(FEATURES).get(feat, feat) for feat in feats)}"
            for gene, feats in summary.manual_feature_overrides.items()
        )
        note = override_text
    else:
        note = ""
    c.setFillColor(MUTED)
    c.setFont(FONT, 6.8)
    for i, line in enumerate(simpleSplit(note, FONT, 6.8, w - 28)[:2]):
        c.drawString(x + 14, y + 17 - i * 8, line)


def build_pdf(summaries: list[SubsetSummary]) -> None:
    c = canvas.Canvas(str(OUT_PDF), pagesize=landscape(letter))
    c.setTitle("Figure 5C-5D query-feature distributions")

    c.setFillColor(colors.white)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 14)
    c.drawString(42, 570, "Distribution of query features across target-gene subsets")
    c.setFillColor(MUTED)
    c.setFont(FONT, 8.2)
    c.drawString(
        42,
        553,
        "Bars show the number and percentage of target genes assigned to each GO-C or network-derived feature.",
    )

    panel_w = (PAGE_W - 94) / 2
    panel_h = 470
    draw_feature_panel(c, summaries[0], "C", 36, 52, panel_w, panel_h)
    draw_feature_panel(c, summaries[1], "D", 58 + panel_w, 52, panel_w, panel_h)

    c.showPage()
    c.save()


def main() -> None:
    feature_matrix = pd.read_csv(ALL_HUMAN_FEATURES_FILE)
    primary_genes = parse_primary_genes()
    jurkat_genes = parse_jurkat_genes()

    primary = summarize_subset(
        "Primary A549/scGPT subset",
        "69 unique perturbation target genes",
        primary_genes,
        feature_matrix,
        PRIMARY,
        PRIMARY_LIGHT,
        manual_feature_overrides={"RHOXF2BB": ["is_other_component_or_complex"]},
    )
    jurkat = summarize_subset(
        "Jurkat C2S validation subset",
        "62 held-out target genes",
        jurkat_genes,
        feature_matrix,
        VALIDATION,
        VALIDATION_LIGHT,
    )
    summaries = [primary, jurkat]
    write_csv(summaries)
    build_pdf(summaries)
    print(f"Saved {OUT_PDF}")
    print(f"Saved {OUT_CSV}")
    for summary in summaries:
        print(
            f"{summary.name}: n={len(summary.genes)}, mapped={len(summary.mapped_genes)}, "
            f"missing={len(summary.missing_genes)}"
        )


if __name__ == "__main__":
    main()
