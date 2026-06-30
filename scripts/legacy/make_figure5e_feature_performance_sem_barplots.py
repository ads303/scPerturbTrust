from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas


BASE_DIR = Path(__file__).resolve().parent
AIM3_DIR = Path("/Users/adityasriram/Documents/AIM3")

PRIMARY_FEATURES_CSV = AIM3_DIR / "perturbations+features_scgpt.csv"
PRIMARY_METRICS_CSV = AIM3_DIR / "perturbations+metrics_scgpt.csv"
C2S_RESULTS_CSV = Path(
    "/Users/adityasriram/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "Park, HJ's files - C2S_GenAISHAP/results/4_out/4_out/"
    "results_PearsonR_allAvailFeatures_62genes_pointEst_top200.csv"
)

OUT_PDF = BASE_DIR / "figure5e_scgpt_c2s_feature_performance_sem_barplots.pdf"
OUT_CSV = BASE_DIR / "figure5e_scgpt_c2s_feature_performance_sem_barplots_stats.csv"

PAGE_W, PAGE_H = 1008, 648
FONT = "Helvetica"
FONT_BOLD = "Helvetica-Bold"

INK = colors.HexColor("#1B2633")
TEXT = colors.HexColor("#2B3746")
MUTED = colors.HexColor("#687789")
RULE = colors.HexColor("#C4CED9")
LIGHT_RULE = colors.HexColor("#E8EDF2")
ROW_SHADE = colors.HexColor("#FAFBFD")

PRIMARY_IN = colors.HexColor("#2E75A8")
PRIMARY_OUT = colors.HexColor("#E4BE62")
VALIDATION_IN = colors.HexColor("#2F8C55")
VALIDATION_OUT = colors.HexColor("#D89A4A")


FEATURE_SPECS = [
    ("is_mitochondrial", "is_mitochondrial", "Mitochondrial"),
    ("is_nucleus_chromatin", "is_nucleus_chromatin", "Nucleus / chromatin"),
    ("is_nucleolus_nuclear_body", "is_nucleolus_nuclear_body", "Nucleolus / nuclear body"),
    ("is_rnp_translation_complex", "is_rnp_translation_complex", "RNP / translation"),
    ("is_cytosol_cytoplasm", "is_cytosol_cytoplasm", "Cytosol / cytoplasm"),
    ("is_cytoskeleton_centrosome", "is_cytoskeleton_centrosome", "Cytoskeleton / centrosome"),
    ("is_plasma_membrane_surface", "is_plasma_membrane_surface", "Plasma membrane / surface"),
    ("is_endomembrane_vesicle", "is_endomembrane_vesicle", "Endomembrane / vesicle"),
    ("is_extracellular_matrix", "is_extracellular_matrix", "Extracellular matrix"),
    ("cc_rich", "is_cc_rich", "CC rich"),
    ("cc_compartment_diverse", "is_cc_compartment_diverse", "Compartment diverse"),
    ("is_tf", "is_tf", "TF target"),
]


@dataclass(frozen=True)
class GroupStats:
    mean: float
    sem: float
    n: int


@dataclass(frozen=True)
class FeatureStats:
    feature_label: str
    dataset: str
    feature_column: str
    metric_column: str
    in_stats: GroupStats
    out_stats: GroupStats
    p_value: float
    rank_biserial: float


def parse_perturbation_genes(pert: str) -> list[str]:
    return [
        part.strip()
        for part in str(pert).split("+")
        if part.strip() and part.strip().lower() != "ctrl"
    ]


def rankdata(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda idx: values[idx])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def mann_whitney_rank_biserial(in_values: np.ndarray, out_values: np.ndarray) -> tuple[float, float]:
    x = [float(v) for v in in_values if np.isfinite(v)]
    y = [float(v) for v in out_values if np.isfinite(v)]
    n_in, n_out = len(x), len(y)
    if n_in == 0 or n_out == 0:
        return math.nan, math.nan

    values = x + y
    ranks = rankdata(values)
    rank_sum_in = sum(ranks[:n_in])
    u_in = rank_sum_in - n_in * (n_in + 1) / 2.0
    rank_biserial = (2.0 * u_in / (n_in * n_out)) - 1.0

    n_total = n_in + n_out
    tie_counts: dict[float, int] = {}
    for v in values:
        tie_counts[v] = tie_counts.get(v, 0) + 1
    tie_term = sum(count**3 - count for count in tie_counts.values())
    variance = n_in * n_out / 12.0 * (
        (n_total + 1.0) - tie_term / (n_total * (n_total - 1.0))
    )
    if variance <= 0:
        return rank_biserial, math.nan

    expected = n_in * n_out / 2.0
    continuity = 0.5 if u_in > expected else (-0.5 if u_in < expected else 0.0)
    z_score = (u_in - expected - continuity) / math.sqrt(variance)
    p_value = 2.0 * (1.0 - NormalDist().cdf(abs(z_score)))
    return rank_biserial, p_value


def summarize_group(values: pd.Series) -> GroupStats:
    arr = pd.to_numeric(values, errors="coerce").dropna().astype(float).to_numpy()
    if len(arr) == 0:
        return GroupStats(mean=math.nan, sem=math.nan, n=0)
    sem = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return GroupStats(mean=float(np.mean(arr)), sem=sem, n=len(arr))


def load_primary_data() -> pd.DataFrame:
    features = pd.read_csv(PRIMARY_FEATURES_CSV)
    metrics = pd.read_csv(PRIMARY_METRICS_CSV)

    join_key = "query_token" if "query_token" in features.columns and "query_token" in metrics.columns else "perturbation"
    merged = features.merge(
        metrics[[join_key, "pearson_corr"]].drop_duplicates(join_key),
        on=join_key,
        how="left",
        validate="m:1",
    )

    merged["pearson_corr"] = pd.to_numeric(merged["pearson_corr"], errors="coerce")
    merged["is_tf"] = pd.to_numeric(
        merged.get("tf_target_count_sum_collectri", pd.Series(0, index=merged.index)),
        errors="coerce",
    ).fillna(0).gt(0).astype(int)
    return merged


def load_c2s_data() -> pd.DataFrame:
    data = pd.read_csv(C2S_RESULTS_CSV)
    data["r_all"] = pd.to_numeric(data["r_all"], errors="coerce")
    data["p_all"] = pd.to_numeric(data["p_all"], errors="coerce")
    return data


def compute_stats() -> list[FeatureStats]:
    primary = load_primary_data()
    c2s = load_c2s_data()

    stats: list[FeatureStats] = []
    for primary_col, c2s_col, label in FEATURE_SPECS:
        for dataset, df, feature_col, metric_col in [
            ("Primary scGPT", primary, primary_col, "pearson_corr"),
            ("Jurkat C2S validation", c2s, c2s_col, "r_all"),
        ]:
            if feature_col not in df.columns:
                raise KeyError(f"Missing feature column {feature_col!r} for {dataset}")

            tmp = df[[feature_col, metric_col]].copy()
            tmp[feature_col] = pd.to_numeric(tmp[feature_col], errors="coerce").fillna(0).astype(int)
            tmp[metric_col] = pd.to_numeric(tmp[metric_col], errors="coerce")

            in_values = tmp.loc[tmp[feature_col] == 1, metric_col].dropna().astype(float).to_numpy()
            out_values = tmp.loc[tmp[feature_col] == 0, metric_col].dropna().astype(float).to_numpy()
            rg, p = mann_whitney_rank_biserial(in_values, out_values)

            stats.append(
                FeatureStats(
                    feature_label=label,
                    dataset=dataset,
                    feature_column=feature_col,
                    metric_column=metric_col,
                    in_stats=summarize_group(pd.Series(in_values)),
                    out_stats=summarize_group(pd.Series(out_values)),
                    p_value=p,
                    rank_biserial=rg,
                )
            )
    return stats


def p_to_text(p_value: float) -> str:
    if not math.isfinite(p_value):
        return "p=n/a"
    if p_value < 1e-3:
        return f"p={p_value:.1e}"
    return f"p={p_value:.3f}"


def p_to_star(p_value: float) -> str:
    if not math.isfinite(p_value):
        return ""
    if p_value < 1e-4:
        return "****"
    if p_value < 1e-3:
        return "***"
    if p_value < 1e-2:
        return "**"
    if p_value < 5e-2:
        return "*"
    return ""


def write_stats_csv(stats: list[FeatureStats]) -> None:
    fieldnames = [
        "feature_label",
        "dataset",
        "feature_column",
        "metric_column",
        "n_in",
        "n_not_in",
        "mean_in",
        "mean_not_in",
        "sem_in",
        "sem_not_in",
        "rank_biserial_rg",
        "mann_whitney_p_value",
    ]
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in stats:
            writer.writerow(
                {
                    "feature_label": item.feature_label,
                    "dataset": item.dataset,
                    "feature_column": item.feature_column,
                    "metric_column": item.metric_column,
                    "n_in": item.in_stats.n,
                    "n_not_in": item.out_stats.n,
                    "mean_in": item.in_stats.mean,
                    "mean_not_in": item.out_stats.mean,
                    "sem_in": item.in_stats.sem,
                    "sem_not_in": item.out_stats.sem,
                    "rank_biserial_rg": item.rank_biserial,
                    "mann_whitney_p_value": item.p_value,
                }
            )


def paired_feature_stats(stats: list[FeatureStats]) -> list[tuple[str, FeatureStats, FeatureStats]]:
    by_key = {(s.feature_label, s.dataset): s for s in stats}
    pairs = []
    for _, _, label in FEATURE_SPECS:
        pairs.append((label, by_key[(label, "Primary scGPT")], by_key[(label, "Jurkat C2S validation")]))
    return pairs


def value_limits(items: list[FeatureStats]) -> tuple[float, float]:
    vals = []
    for item in items:
        vals.extend(
            [
                item.in_stats.mean - item.in_stats.sem,
                item.in_stats.mean + item.in_stats.sem,
                item.out_stats.mean - item.out_stats.sem,
                item.out_stats.mean + item.out_stats.sem,
                0.0,
            ]
        )
    lo = min(v for v in vals if math.isfinite(v))
    hi = max(v for v in vals if math.isfinite(v))
    pad = 0.08 * (hi - lo if hi > lo else 1.0)
    return lo - pad, hi + pad


def draw_text_lines(c: canvas.Canvas, text: str, x: float, y: float, width: float, font_size: float, leading: float) -> None:
    c.setFont(FONT, font_size)
    for i, line in enumerate(simpleSplit(text, FONT, font_size, width)):
        c.drawString(x, y - i * leading, line)


def draw_legend(c: canvas.Canvas, x: float, y: float) -> None:
    items = [
        (PRIMARY_IN, "In feature"),
        (PRIMARY_OUT, "Not in feature"),
    ]
    c.setFont(FONT, 8)
    c.setFillColor(TEXT)
    cursor = x
    for color, label in items:
        c.setFillColor(color)
        c.roundRect(cursor, y - 6, 12, 7, 1.5, stroke=0, fill=1)
        c.setFillColor(TEXT)
        c.drawString(cursor + 17, y - 5, label)
        cursor += 86


def nice_ticks(lo: float, hi: float, n: int = 4) -> list[float]:
    span = hi - lo
    if span <= 0:
        return [lo]
    if span <= 0.30:
        step = 0.05
    elif span <= 1.00:
        step = 0.25
    else:
        step = None
    if step is not None:
        start = math.ceil((lo - 1e-9) / step) * step
        ticks = []
        value = start
        while value <= hi + 1e-9:
            ticks.append(round(value, 6))
            value += step
        return ticks

    raw_step = span / max(n - 1, 1)
    exponent = math.floor(math.log10(abs(raw_step))) if raw_step else 0
    base = raw_step / (10**exponent)
    if base <= 1:
        nice_base = 1
    elif base <= 2:
        nice_base = 2
    elif base <= 5:
        nice_base = 5
    else:
        nice_base = 10
    step = nice_base * (10**exponent)
    start = math.floor(lo / step) * step
    ticks = []
    value = start
    while value <= hi + 1e-9:
        if value >= lo - 1e-9:
            ticks.append(round(value, 6))
        value += step
    return ticks[:6]


def map_x(value: float, lo: float, hi: float, x0: float, x1: float) -> float:
    return x0 + (value - lo) / (hi - lo) * (x1 - x0)


def draw_sem_bar_group(
    c: canvas.Canvas,
    item: FeatureStats,
    x0: float,
    x1: float,
    y_center: float,
    row_h: float,
    lo: float,
    hi: float,
    in_color: colors.Color,
    out_color: colors.Color,
) -> None:
    zero_x = map_x(0.0, lo, hi, x0, x1)
    c.setStrokeColor(LIGHT_RULE)
    c.setLineWidth(0.45)
    c.line(zero_x, y_center - row_h * 0.36, zero_x, y_center + row_h * 0.36)

    groups = [
        (item.in_stats, in_color, y_center + row_h * 0.18),
        (item.out_stats, out_color, y_center - row_h * 0.18),
    ]
    bar_h = 6.8
    for group, color, y in groups:
        if not math.isfinite(group.mean):
            continue
        mean_x = map_x(group.mean, lo, hi, x0, x1)
        left = min(zero_x, mean_x)
        width = abs(mean_x - zero_x)
        c.setFillColor(color)
        c.roundRect(left, y - bar_h / 2, max(width, 1.0), bar_h, 1.7, stroke=0, fill=1)

        sem_lo = map_x(group.mean - group.sem, lo, hi, x0, x1)
        sem_hi = map_x(group.mean + group.sem, lo, hi, x0, x1)
        c.setStrokeColor(INK)
        c.setLineWidth(0.75)
        c.line(sem_lo, y, sem_hi, y)
        c.line(sem_lo, y - 3.4, sem_lo, y + 3.4)
        c.line(sem_hi, y - 3.4, sem_hi, y + 3.4)

    stat_text = f"{p_to_text(item.p_value)}; r_g={item.rank_biserial:+.2f}"
    star = p_to_star(item.p_value)
    c.setFillColor(TEXT)
    c.setFont(FONT, 6.7)
    c.drawRightString(x1, y_center + row_h * 0.33, stat_text)
    if star:
        c.setFont(FONT_BOLD, 8.5)
        c.drawCentredString((x0 + x1) / 2, y_center + row_h * 0.33, star)

    c.setFillColor(MUTED)
    c.setFont(FONT, 6.2)
    c.drawRightString(x1, y_center - row_h * 0.36, f"n={item.in_stats.n}/{item.out_stats.n}")


def draw_axis(c: canvas.Canvas, x0: float, x1: float, y: float, lo: float, hi: float, label: str) -> None:
    c.setStrokeColor(RULE)
    c.setLineWidth(0.55)
    c.line(x0, y, x1, y)
    c.setFillColor(MUTED)
    c.setFont(FONT, 6.8)
    for tick in nice_ticks(lo, hi):
        tx = map_x(tick, lo, hi, x0, x1)
        c.setStrokeColor(RULE)
        c.line(tx, y, tx, y - 3)
        tick_label = f"{tick:.2f}".rstrip("0").rstrip(".")
        c.drawCentredString(tx, y - 12, tick_label)
    c.setFont(FONT_BOLD, 7.2)
    c.drawCentredString((x0 + x1) / 2, y - 25, label)


def build_pdf(stats: list[FeatureStats]) -> None:
    pairs = paired_feature_stats(stats)
    primary_stats = [p for _, p, _ in pairs]
    c2s_stats = [v for _, _, v in pairs]
    primary_lo, primary_hi = value_limits(primary_stats)
    c2s_lo, c2s_hi = value_limits(c2s_stats)
    primary_lo, primary_hi = min(0.0, primary_lo), max(0.75, primary_hi)
    c2s_lo, c2s_hi = min(-0.05, c2s_lo), max(0.15, c2s_hi)

    c = canvas.Canvas(str(OUT_PDF), pagesize=(PAGE_W, PAGE_H))
    c.setTitle("Figure 5E feature performance comparison")

    c.setFillColor(colors.white)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 18)
    c.drawString(42, 608, "E")
    c.setFont(FONT_BOLD, 14.5)
    c.drawString(72, 609, "Feature-wise prediction performance in primary and C2S validation analyses")

    c.setFillColor(MUTED)
    draw_text_lines(
        c,
        "Bars show mean performance for targets in versus not in each query feature; whiskers show SEM. "
        "p and r_g are from a two-sided Mann-Whitney comparison, with positive r_g indicating higher performance in the feature-positive group.",
        72,
        590,
        810,
        7.7,
        10,
    )
    draw_legend(c, 822, 589)

    label_x = 46
    label_w = 152
    primary_x0, primary_x1 = 220, 540
    c2s_x0, c2s_x1 = 628, 948
    top_y = 544
    bottom_y = 88
    row_h = (top_y - bottom_y) / len(pairs)

    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 10.5)
    c.drawCentredString((primary_x0 + primary_x1) / 2, 560, "Primary scGPT")
    c.drawCentredString((c2s_x0 + c2s_x1) / 2, 560, "Jurkat C2S validation")
    c.setFillColor(MUTED)
    c.setFont(FONT, 7.2)
    c.drawCentredString((primary_x0 + primary_x1) / 2, 548, "Pearson R")
    c.drawCentredString((c2s_x0 + c2s_x1) / 2, 548, "r_all")

    c.setStrokeColor(RULE)
    c.setLineWidth(0.75)
    c.line(primary_x1 + 38, bottom_y - 6, primary_x1 + 38, top_y + 10)

    for i, (label, primary, c2s) in enumerate(pairs):
        y_center = top_y - i * row_h - row_h / 2
        if i % 2 == 0:
            c.setFillColor(ROW_SHADE)
            c.rect(36, y_center - row_h / 2 + 1, PAGE_W - 72, row_h - 2, stroke=0, fill=1)

        c.setFillColor(TEXT)
        c.setFont(FONT_BOLD, 7.5)
        label_lines = simpleSplit(label, FONT_BOLD, 7.5, label_w)
        for j, line in enumerate(label_lines[:2]):
            c.drawString(label_x, y_center + 4 - j * 9, line)

        draw_sem_bar_group(c, primary, primary_x0, primary_x1, y_center, row_h, primary_lo, primary_hi, PRIMARY_IN, PRIMARY_OUT)
        draw_sem_bar_group(c, c2s, c2s_x0, c2s_x1, y_center, row_h, c2s_lo, c2s_hi, PRIMARY_IN, PRIMARY_OUT)

    draw_axis(c, primary_x0, primary_x1, 58, primary_lo, primary_hi, "Mean Pearson R ± SEM")
    draw_axis(c, c2s_x0, c2s_x1, 58, c2s_lo, c2s_hi, "Mean r_all ± SEM")

    c.setFillColor(MUTED)
    c.setFont(FONT, 6.5)
    c.drawString(46, 29, "In/Not-in sample sizes are shown as n=in/not-in for each feature and analysis.")

    c.showPage()
    c.save()


def main() -> None:
    stats = compute_stats()
    write_stats_csv(stats)
    build_pdf(stats)
    print(f"Saved {OUT_PDF}")
    print(f"Saved {OUT_CSV}")


if __name__ == "__main__":
    main()
