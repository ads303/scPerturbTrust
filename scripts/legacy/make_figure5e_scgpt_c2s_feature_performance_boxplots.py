from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from reportlab.lib import colors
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

OUT_PDF = BASE_DIR / "figure5e_scgpt_c2s_feature_performance_boxplots.pdf"
OUT_CSV = BASE_DIR / "figure5e_scgpt_c2s_feature_performance_boxplots_stats.csv"

PAGE_W, PAGE_H = 1008, 648
FONT = "Helvetica"
FONT_BOLD = "Helvetica-Bold"

INK = colors.HexColor("#111820")
TEXT = colors.HexColor("#242C35")
MUTED = colors.HexColor("#66717E")
RULE = colors.HexColor("#B9C1CB")
LIGHT_RULE = colors.HexColor("#E4E8ED")

IN_FILL = colors.HexColor("#AFC9DC")
OUT_FILL = colors.HexColor("#EAD9A9")
POINT = colors.HexColor("#2E7EAF")
STAT_GUTTER = 82


# TF target is intentionally excluded from this panel.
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
]


@dataclass(frozen=True)
class GroupData:
    values: np.ndarray
    n: int
    mean: float
    sem: float
    q1: float
    median: float
    q3: float
    whisker_low: float
    whisker_high: float
    outliers: np.ndarray


@dataclass(frozen=True)
class FeatureStats:
    feature_label: str
    dataset: str
    feature_column: str
    metric_column: str
    in_group: GroupData
    out_group: GroupData
    p_value: float
    rank_biserial: float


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
    rank_biserial = 2.0 * u_in / (n_in * n_out) - 1.0

    n_total = n_in + n_out
    tie_counts: dict[float, int] = {}
    for value in values:
        tie_counts[value] = tie_counts.get(value, 0) + 1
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


def summarize_values(values: pd.Series) -> GroupData:
    arr = pd.to_numeric(values, errors="coerce").dropna().astype(float).to_numpy()
    arr = np.sort(arr[np.isfinite(arr)])
    if len(arr) == 0:
        return GroupData(arr, 0, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, np.array([]))

    q1, median, q3 = np.percentile(arr, [25, 50, 75])
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr
    non_outliers = arr[(arr >= low_fence) & (arr <= high_fence)]
    whisker_low = float(non_outliers.min()) if len(non_outliers) else float(arr.min())
    whisker_high = float(non_outliers.max()) if len(non_outliers) else float(arr.max())
    outliers = arr[(arr < whisker_low) | (arr > whisker_high)]
    sem = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return GroupData(
        values=arr,
        n=len(arr),
        mean=float(np.mean(arr)),
        sem=sem,
        q1=float(q1),
        median=float(median),
        q3=float(q3),
        whisker_low=whisker_low,
        whisker_high=whisker_high,
        outliers=outliers,
    )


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
            in_values = tmp.loc[tmp[feature_col] == 1, metric_col].dropna()
            out_values = tmp.loc[tmp[feature_col] == 0, metric_col].dropna()
            rg, p_value = mann_whitney_rank_biserial(in_values.to_numpy(), out_values.to_numpy())

            stats.append(
                FeatureStats(
                    feature_label=label,
                    dataset=dataset,
                    feature_column=feature_col,
                    metric_column=metric_col,
                    in_group=summarize_values(in_values),
                    out_group=summarize_values(out_values),
                    p_value=p_value,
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
    fields = [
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
        "median_in",
        "median_not_in",
        "rank_biserial_rg",
        "mann_whitney_p_value",
    ]
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in stats:
            writer.writerow(
                {
                    "feature_label": item.feature_label,
                    "dataset": item.dataset,
                    "feature_column": item.feature_column,
                    "metric_column": item.metric_column,
                    "n_in": item.in_group.n,
                    "n_not_in": item.out_group.n,
                    "mean_in": item.in_group.mean,
                    "mean_not_in": item.out_group.mean,
                    "sem_in": item.in_group.sem,
                    "sem_not_in": item.out_group.sem,
                    "median_in": item.in_group.median,
                    "median_not_in": item.out_group.median,
                    "rank_biserial_rg": item.rank_biserial,
                    "mann_whitney_p_value": item.p_value,
                }
            )


def paired_stats(stats: list[FeatureStats]) -> list[tuple[str, FeatureStats, FeatureStats]]:
    by_key = {(item.feature_label, item.dataset): item for item in stats}
    return [
        (label, by_key[(label, "Primary scGPT")], by_key[(label, "Jurkat C2S validation")])
        for _, _, label in FEATURE_SPECS
    ]


def value_limits(items: list[FeatureStats]) -> tuple[float, float]:
    values = []
    for item in items:
        values.extend(item.in_group.values.tolist())
        values.extend(item.out_group.values.tolist())
        values.append(0.0)
    lo = min(values)
    hi = max(values)
    pad = 0.08 * (hi - lo if hi > lo else 1.0)
    return lo - pad, hi + pad


def map_x(value: float, lo: float, hi: float, x0: float, x1: float) -> float:
    return x0 + (value - lo) / (hi - lo) * (x1 - x0)


def clipped_x(value: float, lo: float, hi: float, x0: float, x1: float) -> float:
    return map_x(min(max(value, lo), hi), lo, hi, x0, x1)


def nice_ticks(lo: float, hi: float) -> list[float]:
    span = hi - lo
    step = 0.25 if span > 0.35 else 0.05
    start = math.ceil((lo - 1e-9) / step) * step
    ticks = []
    value = start
    while value <= hi + 1e-9:
        ticks.append(round(value, 6))
        value += step
    return ticks


def draw_boxplot(
    c: canvas.Canvas,
    group: GroupData,
    x0: float,
    x1: float,
    y: float,
    lo: float,
    hi: float,
    fill: colors.Color,
    point_seed: int,
) -> None:
    if group.n == 0:
        return

    box_h = 10.5
    whisker_h = 6.0
    q1 = clipped_x(group.q1, lo, hi, x0, x1)
    q3 = clipped_x(group.q3, lo, hi, x0, x1)
    med = clipped_x(group.median, lo, hi, x0, x1)
    whisk_low = clipped_x(group.whisker_low, lo, hi, x0, x1)
    whisk_high = clipped_x(group.whisker_high, lo, hi, x0, x1)

    rng = np.random.default_rng(point_seed)
    vals = group.values if len(group.values) <= 60 else rng.choice(group.values, size=60, replace=False)
    c.setFillColor(POINT)
    for value in vals:
        px = clipped_x(float(value), lo, hi, x0, x1)
        py = y + float(rng.uniform(-4.3, 4.3))
        c.circle(px, py, 1.05, stroke=0, fill=1)

    c.setStrokeColor(INK)
    c.setLineWidth(0.7)
    c.line(whisk_low, y, q1, y)
    c.line(q3, y, whisk_high, y)
    c.line(whisk_low, y - whisker_h / 2, whisk_low, y + whisker_h / 2)
    c.line(whisk_high, y - whisker_h / 2, whisk_high, y + whisker_h / 2)

    c.setFillColor(fill)
    c.setStrokeColor(INK)
    c.setLineWidth(0.75)
    c.rect(q1, y - box_h / 2, max(q3 - q1, 1.2), box_h, stroke=1, fill=1)
    c.setStrokeColor(colors.HexColor("#C33A33"))
    c.setLineWidth(1.0)
    c.line(med, y - box_h / 2, med, y + box_h / 2)


def draw_dataset_pair(
    c: canvas.Canvas,
    item: FeatureStats,
    x0: float,
    x1: float,
    y_center: float,
    lo: float,
    hi: float,
    row_index: int,
    dataset_offset: int,
) -> None:
    c.setStrokeColor(LIGHT_RULE)
    c.setLineWidth(0.45)
    plot_x1 = x1 - STAT_GUTTER
    zero_x = map_x(0.0, lo, hi, x0, plot_x1)
    c.line(zero_x, y_center - 17, zero_x, y_center + 17)
    draw_boxplot(c, item.in_group, x0, plot_x1, y_center + 7.5, lo, hi, IN_FILL, 1000 + row_index * 5 + dataset_offset)
    draw_boxplot(c, item.out_group, x0, plot_x1, y_center - 9.5, lo, hi, OUT_FILL, 2000 + row_index * 5 + dataset_offset)

    c.setFillColor(TEXT)
    c.setFont(FONT, 6.6)
    stat_text = f"{p_to_text(item.p_value)}\nr_g={item.rank_biserial:+.2f}"
    for j, line in enumerate(stat_text.split("\n")):
        c.drawRightString(x1, y_center + 8 - j * 8, line)

    star = p_to_star(item.p_value)
    if star:
        bracket_x = plot_x1 + 10
        arm = 7
        y_top = y_center + 7.5
        y_bot = y_center - 9.5
        c.setStrokeColor(INK)
        c.setLineWidth(0.75)
        c.line(bracket_x - arm, y_top, bracket_x, y_top)
        c.line(bracket_x, y_bot, bracket_x, y_top)
        c.line(bracket_x - arm, y_bot, bracket_x, y_bot)
        c.setFillColor(INK)
        c.setFont(FONT_BOLD, 8.5)
        c.drawString(bracket_x + 4, y_center - 2, star)

    c.setFillColor(MUTED)
    c.setFont(FONT, 6.0)
    c.drawRightString(x1, y_center - 17, f"n={item.in_group.n}/{item.out_group.n}")


def draw_axis(c: canvas.Canvas, x0: float, x1: float, y: float, lo: float, hi: float, label: str) -> None:
    axis_x1 = x1 - STAT_GUTTER
    c.setStrokeColor(RULE)
    c.setLineWidth(0.55)
    c.line(x0, y, axis_x1, y)
    c.setFillColor(MUTED)
    c.setFont(FONT, 6.7)
    for tick in nice_ticks(lo, hi):
        tx = map_x(tick, lo, hi, x0, axis_x1)
        c.setStrokeColor(RULE)
        c.line(tx, y, tx, y - 3)
        tick_label = f"{tick:.2f}".rstrip("0").rstrip(".")
        c.drawCentredString(tx, y - 12, tick_label)
    c.setFillColor(TEXT)
    label_lines = label.split("\n")
    c.setFont(FONT_BOLD, 7.3)
    c.drawCentredString((x0 + axis_x1) / 2, y - 25, label_lines[0])
    if len(label_lines) > 1:
        c.setFillColor(MUTED)
        c.setFont(FONT, 6.6)
        c.drawCentredString((x0 + axis_x1) / 2, y - 35, label_lines[1])


def draw_legend(c: canvas.Canvas, x: float, y: float) -> None:
    c.setStrokeColor(RULE)
    c.setLineWidth(0.45)
    c.line(x, y - 12, x + 126, y - 12)

    c.setFont(FONT, 7.3)
    for i, (fill, label) in enumerate([(IN_FILL, "In feature"), (OUT_FILL, "Not in feature")]):
        xx = x + i * 70
        c.setFillColor(fill)
        c.setStrokeColor(INK)
        c.rect(xx, y - 4, 11, 7, stroke=1, fill=1)
        c.setFillColor(TEXT)
        c.drawString(xx + 16, y - 3, label)


def draw_wrapped(c: canvas.Canvas, text: str, x: float, y: float, width: float, size: float, leading: float) -> None:
    c.setFont(FONT, size)
    for i, line in enumerate(simpleSplit(text, FONT, size, width)):
        c.drawString(x, y - i * leading, line)


def build_pdf(stats: list[FeatureStats]) -> None:
    pairs = paired_stats(stats)
    primary_stats = [item for _, item, _ in pairs]
    c2s_stats = [item for _, _, item in pairs]
    primary_lo, primary_hi = value_limits(primary_stats)
    c2s_lo, c2s_hi = value_limits(c2s_stats)

    c = canvas.Canvas(str(OUT_PDF), pagesize=(PAGE_W, PAGE_H))
    c.setTitle("Figure 5E feature performance comparison")
    c.setFillColor(colors.white)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 18)
    c.drawString(42, 610, "E")
    c.setFont(FONT_BOLD, 14)
    c.drawString(72, 611, "Feature-stratified prediction performance across primary and C2S validation analyses")

    c.setFillColor(MUTED)
    draw_wrapped(
        c,
        "Horizontal boxplots compare feature-positive and feature-negative targets. Points denote individual perturbations or target genes.",
        72,
        591,
        650,
        7.7,
        10,
    )
    draw_legend(c, 750, 589)

    label_x = 46
    label_w = 150
    primary_x0, primary_x1 = 218, 552
    c2s_x0, c2s_x1 = 632, 966
    top_y = 544
    bottom_y = 88
    row_h = (top_y - bottom_y) / len(pairs)

    c.setFillColor(INK)
    c.setFont(FONT_BOLD, 10.5)
    c.drawCentredString((primary_x0 + primary_x1 - STAT_GUTTER) / 2, 560, "Primary scGPT")
    c.drawCentredString((c2s_x0 + c2s_x1 - STAT_GUTTER) / 2, 560, "Jurkat C2S validation")
    c.setFillColor(MUTED)
    c.setFont(FONT, 7.1)
    c.drawCentredString((primary_x0 + primary_x1 - STAT_GUTTER) / 2, 548, "DE20-gene Pearson R")
    c.drawCentredString((c2s_x0 + c2s_x1 - STAT_GUTTER) / 2, 548, "Reliable-gene Pearson R")

    c.setStrokeColor(RULE)
    c.setLineWidth(0.7)
    c.line(primary_x1 + 36, bottom_y - 5, primary_x1 + 36, top_y + 8)

    for i, (label, primary, c2s) in enumerate(pairs):
        y_center = top_y - i * row_h - row_h / 2
        c.setStrokeColor(LIGHT_RULE)
        c.setLineWidth(0.35)
        c.line(38, y_center - row_h / 2 + 2, PAGE_W - 42, y_center - row_h / 2 + 2)

        c.setFillColor(TEXT)
        c.setFont(FONT_BOLD, 7.5)
        lines = simpleSplit(label, FONT_BOLD, 7.5, label_w)
        for j, line in enumerate(lines[:2]):
            c.drawString(label_x, y_center + 4 - j * 9, line)

        draw_dataset_pair(c, primary, primary_x0, primary_x1, y_center, primary_lo, primary_hi, i, 0)
        draw_dataset_pair(c, c2s, c2s_x0, c2s_x1, y_center, c2s_lo, c2s_hi, i, 1)

    c.setStrokeColor(LIGHT_RULE)
    c.line(38, top_y + 2, PAGE_W - 42, top_y + 2)
    draw_axis(c, primary_x0, primary_x1, 58, primary_lo, primary_hi, "Pearson correlation\nDE20 genes")
    draw_axis(c, c2s_x0, c2s_x1, 58, c2s_lo, c2s_hi, "Pearson correlation\nreliable genes (r_all)")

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
