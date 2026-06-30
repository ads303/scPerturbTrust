from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pandas as pd


AIM3 = Path("/Users/adityasriram/Documents/AIM3")
OUT = Path("6-2-26-Fig2_BCD_boxplots_largefont.pdf")
STATS_OUT = Path("6-2-26-Fig2_BCD_boxplots_stats.csv")

METRICS = AIM3 / "perturbations+metrics_scgpt.csv"
FEATURES = AIM3 / "perturbations+features_scgpt.csv"
HOUSEKEEPING = AIM3 / "FIG1-2-3-AIM3-paper1" / "FIG1_housekeeping_matched_perturbations.csv"
WILCOX_DIR = AIM3 / "wilcoxan_boxplot_results_scGPT_features"
CATEGORY_TESTS = WILCOX_DIR / "fig2_scgpt_wilcoxon_tests_category_1v0.csv"
FEATURE_TESTS = WILCOX_DIR / "fig2_feature_wilcoxon_tests.csv"


def escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class SimplePDF:
    def __init__(self, width: float, height: float):
        self.width = width
        self.height = height
        self.commands: list[str] = []

    def color(self, rgb):
        r, g, b = rgb
        return f"{r:.4f} {g:.4f} {b:.4f}"

    def set_stroke(self, rgb):
        self.commands.append(f"{self.color(rgb)} RG")

    def set_fill(self, rgb):
        self.commands.append(f"{self.color(rgb)} rg")

    def line_width(self, w: float):
        self.commands.append(f"{w:.3f} w")

    def line(self, x1, y1, x2, y2, rgb=(0, 0, 0), width=0.8):
        self.set_stroke(rgb)
        self.line_width(width)
        self.commands.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def rect(self, x, y, w, h, fill=None, stroke=(0, 0, 0), width=0.8):
        self.line_width(width)
        if fill is not None:
            self.set_fill(fill)
            self.set_stroke(stroke)
            self.commands.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re B")
        else:
            self.set_stroke(stroke)
            self.commands.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re S")

    def circle(self, x, y, r, fill, stroke=None, width=0.35):
        # Bezier approximation of a circle.
        k = 0.5522847498
        self.set_fill(fill)
        if stroke is None:
            self.commands.append(
                f"{x+r:.2f} {y:.2f} m "
                f"{x+r:.2f} {y+k*r:.2f} {x+k*r:.2f} {y+r:.2f} {x:.2f} {y+r:.2f} c "
                f"{x-k*r:.2f} {y+r:.2f} {x-r:.2f} {y+k*r:.2f} {x-r:.2f} {y:.2f} c "
                f"{x-r:.2f} {y-k*r:.2f} {x-k*r:.2f} {y-r:.2f} {x:.2f} {y-r:.2f} c "
                f"{x+k*r:.2f} {y-r:.2f} {x+r:.2f} {y-k*r:.2f} {x+r:.2f} {y:.2f} c f"
            )
        else:
            self.set_stroke(stroke)
            self.line_width(width)
            self.commands.append(
                f"{x+r:.2f} {y:.2f} m "
                f"{x+r:.2f} {y+k*r:.2f} {x+k*r:.2f} {y+r:.2f} {x:.2f} {y+r:.2f} c "
                f"{x-k*r:.2f} {y+r:.2f} {x-r:.2f} {y+k*r:.2f} {x-r:.2f} {y:.2f} c "
                f"{x-r:.2f} {y-k*r:.2f} {x-k*r:.2f} {y-r:.2f} {x:.2f} {y-r:.2f} c "
                f"{x+k*r:.2f} {y-r:.2f} {x+r:.2f} {y-k*r:.2f} {x+r:.2f} {y:.2f} c B"
            )

    def text(self, x, y, text, size=8, font="F1", rgb=(0, 0, 0), align="left", rotate=0):
        approx_w = 0.52 * size * len(text)
        if align == "center":
            x -= approx_w / 2
        elif align == "right":
            x -= approx_w
        self.set_fill(rgb)
        safe = escape_pdf_text(text)
        if rotate:
            rad = math.radians(rotate)
            a, b = math.cos(rad), math.sin(rad)
            c, d = -math.sin(rad), math.cos(rad)
            self.commands.append(
                f"BT /{font} {size:.2f} Tf {a:.4f} {b:.4f} {c:.4f} {d:.4f} {x:.2f} {y:.2f} Tm ({safe}) Tj ET"
            )
        else:
            self.commands.append(f"BT /{font} {size:.2f} Tf {x:.2f} {y:.2f} Td ({safe}) Tj ET")

    def multiline_text(self, x, y, lines, size=8, font="F1", rgb=(0, 0, 0), align="center", leading=1.1):
        for i, line in enumerate(lines):
            self.text(x, y - i * size * leading, line, size=size, font=font, rgb=rgb, align=align)

    def save(self, path: Path):
        content = "\n".join(self.commands).encode("utf-8")
        objects = []
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objects.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width:.2f} {self.height:.2f}] "
            f"/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>".encode("utf-8")
        )
        objects.append(f"<< /Length {len(content)} >>\nstream\n".encode("utf-8") + content + b"\nendstream")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

        pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        xref = [0]
        for i, obj in enumerate(objects, start=1):
            xref.append(len(pdf))
            pdf.extend(f"{i} 0 obj\n".encode("utf-8"))
            pdf.extend(obj)
            pdf.extend(b"\nendobj\n")
        startxref = len(pdf)
        pdf.extend(f"xref\n0 {len(xref)}\n0000000000 65535 f \n".encode("utf-8"))
        for off in xref[1:]:
            pdf.extend(f"{off:010d} 00000 n \n".encode("utf-8"))
        pdf.extend(
            f"trailer\n<< /Size {len(xref)} /Root 1 0 R >>\nstartxref\n{startxref}\n%%EOF\n".encode("utf-8")
        )
        path.write_bytes(pdf)


def mann_whitney_rank_biserial(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    values = np.concatenate([x, y])
    n1, n0 = len(x), len(y)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(values, dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    u1 = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    rg = 2 * u1 / (n1 * n0) - 1
    n = n1 + n0
    _, counts = np.unique(values, return_counts=True)
    tie_term = np.sum(counts**3 - counts)
    var_u = n1 * n0 / 12.0 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else np.nan
    if var_u > 0:
        z = (u1 - n1 * n0 / 2) / math.sqrt(var_u)
        p = math.erfc(abs(z) / math.sqrt(2))
    else:
        p = np.nan
    return float(p), float(rg)


def p_label(p):
    if not np.isfinite(p):
        return "p=NA"
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def stars(p):
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def box_stats(vals):
    vals = np.asarray(vals, dtype=float)
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    iqr = q3 - q1
    lo_bound, hi_bound = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inlier = vals[(vals >= lo_bound) & (vals <= hi_bound)]
    return {
        "q1": float(q1),
        "median": float(med),
        "q3": float(q3),
        "whislo": float(np.min(inlier) if len(inlier) else np.min(vals)),
        "whishi": float(np.max(inlier) if len(inlier) else np.max(vals)),
    }


def draw_panel(pdf, panel, title, rows, ylabel=True, xlabel=None, legend=False, panel_letter=None):
    x0, y0, w, h = panel
    plot_x0 = x0 + (48 if ylabel else 18)
    plot_y0 = y0 + 55
    plot_w = w - (64 if ylabel else 34)
    plot_h = h - 102
    y_min, y_max = -0.40, 1.20
    y_ticks = np.arange(-0.4, 1.21, 0.2)
    positions = [r["pos"] for r in rows]
    x_min = min(positions) - 0.46
    x_max = max(positions) + 0.46

    def X(v):
        return plot_x0 + (v - x_min) / (x_max - x_min) * plot_w

    def Y(v):
        return plot_y0 + (v - y_min) / (y_max - y_min) * plot_h

    # Panel letter and title.
    if panel_letter:
        pdf.text(x0, y0 + h - 18, panel_letter, size=20, font="F2")
    pdf.text(plot_x0 + plot_w / 2, y0 + h - 20, title, size=9.5, font="F2", align="center")

    # Grid and axes.
    for t in y_ticks:
        pdf.line(plot_x0, Y(t), plot_x0 + plot_w, Y(t), rgb=(0.90, 0.90, 0.90), width=0.5)
        if ylabel:
            pdf.text(plot_x0 - 8, Y(t) - 3, f"{t:.1f}", size=8.4, align="right", rgb=(0.12, 0.12, 0.12))
    pdf.line(plot_x0, plot_y0, plot_x0 + plot_w, plot_y0, width=0.8)
    pdf.line(plot_x0, plot_y0, plot_x0, plot_y0 + plot_h, width=0.8)
    if ylabel:
        pdf.text(x0 + 14, plot_y0 + plot_h / 2 - 35, "Pearson correlation", size=9.3, rotate=90, align="center")
    if xlabel:
        pdf.text(plot_x0 + plot_w / 2, y0 + 10, xlabel, size=8.8, align="center")

    box_w = 0.21
    offset = 0.125
    dot_r = 1.65
    colors = {
        "In": ((0.78, 0.58, 0.39), (0.54, 0.34, 0.18)),
        "Out": ((0.43, 0.52, 0.72), (0.18, 0.26, 0.45)),
    }
    rng = random.Random(17)

    all_stats = []
    for r in rows:
        pos = r["pos"]
        pair_x = {"In": pos - offset, "Out": pos + offset}
        for group in ["In", "Out"]:
            vals = np.asarray(r[group], dtype=float)
            if len(vals) == 0:
                continue
            stats = box_stats(vals)
            fill, point_fill = colors[group]
            cx = X(pair_x[group])
            bw = X(pair_x[group] + box_w / 2) - X(pair_x[group] - box_w / 2)
            # Points behind boxes.
            for val in vals:
                jitter = (rng.random() - 0.5) * bw * 0.72
                pdf.circle(cx + jitter, Y(val), dot_r, fill=point_fill, stroke=(1, 1, 1), width=0.15)
            # Whiskers.
            pdf.line(cx, Y(stats["whislo"]), cx, Y(stats["q1"]), width=0.7, rgb=(0.22, 0.22, 0.22))
            pdf.line(cx, Y(stats["q3"]), cx, Y(stats["whishi"]), width=0.7, rgb=(0.22, 0.22, 0.22))
            cap = bw * 0.32
            pdf.line(cx - cap, Y(stats["whislo"]), cx + cap, Y(stats["whislo"]), width=0.7, rgb=(0.22, 0.22, 0.22))
            pdf.line(cx - cap, Y(stats["whishi"]), cx + cap, Y(stats["whishi"]), width=0.7, rgb=(0.22, 0.22, 0.22))
            # Box and median.
            pdf.rect(cx - bw / 2, Y(stats["q1"]), bw, Y(stats["q3"]) - Y(stats["q1"]), fill=fill, stroke=(0.20, 0.20, 0.20), width=0.75)
            pdf.line(cx - bw / 2, Y(stats["median"]), cx + bw / 2, Y(stats["median"]), width=0.8, rgb=(0.05, 0.05, 0.05))
        # X category labels and n labels.
        label_lines = r["label"].split("\\n")
        pdf.multiline_text(X(pos), plot_y0 - 16, label_lines, size=7.7, align="center", leading=1.0)
        pdf.text(X(pos - offset), plot_y0 - 38, f"n={len(r['In'])}", size=6.8, align="center")
        pdf.text(X(pos + offset), plot_y0 - 38, f"n={len(r['Out'])}", size=6.8, align="center")
        # Bracket and stats annotation.
        bracket_y = 1.035
        left, right = X(pos - offset), X(pos + offset)
        pdf.line(left, Y(bracket_y), right, Y(bracket_y), width=0.75)
        pdf.line(left, Y(bracket_y), left, Y(bracket_y - 0.035), width=0.75)
        pdf.line(right, Y(bracket_y), right, Y(bracket_y - 0.035), width=0.75)
        pdf.text(X(pos), Y(bracket_y + 0.028), stars(r["p"]), size=7.6, font="F2", align="center")
        pdf.multiline_text(X(pos), Y(bracket_y + 0.105), [p_label(r["p"]), f"rg={r['rg']:+.2f}"], size=6.7, align="center", leading=1.0)
        all_stats.append({
            "panel": title,
            "comparison": r["stat_name"],
            "n_in": len(r["In"]),
            "n_out": len(r["Out"]),
            "p_value": r["p"],
            "rank_biserial_rg": r["rg"],
            "stars": stars(r["p"]),
        })

    if legend:
        lx = plot_x0 + plot_w - 55
        ly = y0 + h - 33
        for i, group in enumerate(["In", "Out"]):
            fill, _ = colors[group]
            pdf.rect(lx, ly - i * 13, 9, 8, fill=fill, stroke=(0.25, 0.25, 0.25), width=0.5)
            pdf.text(lx + 13, ly - i * 13 + 1, group, size=7.4)

    return all_stats


def main():
    metrics = pd.read_csv(METRICS)
    features = pd.read_csv(FEATURES)
    df = metrics.merge(
        features.drop(columns=["user_input", "model_name", "category", "n_genes", "query_token"], errors="ignore"),
        on="perturbation",
        how="left",
    )
    hk = pd.read_csv(HOUSEKEEPING)
    hk_set = set(hk["perturbation"].astype(str))
    df["is_housekeeping_gene"] = df["perturbation"].astype(str).isin(hk_set).astype(int)

    category_tests = pd.read_csv(CATEGORY_TESTS).set_index("category_type")
    feature_tests = pd.read_csv(FEATURE_TESTS).set_index("feature")

    def make_rows(cols_labels, tests=None, pos_gap=0.78):
        rows = []
        for i, (col, lab) in enumerate(cols_labels):
            in_vals = df.loc[df[col].astype(int) == 1, "pearson_corr"].dropna().to_numpy()
            out_vals = df.loc[df[col].astype(int) == 0, "pearson_corr"].dropna().to_numpy()
            p, rg = mann_whitney_rank_biserial(in_vals, out_vals)
            if tests is not None and col in tests.index and "p_value" in tests.columns:
                p = float(tests.loc[col, "p_value"])
            rows.append({
                "pos": i * pos_gap,
                "label": lab,
                "stat_name": col,
                "In": in_vals,
                "Out": out_vals,
                "p": p,
                "rg": rg,
            })
        return rows

    rows_b = make_rows(
        [
            ("category_unseen_single", "unseen\\nsingle"),
            ("category_combo_seen0", "combo\\nseen0"),
            ("category_combo_seen1", "combo\\nseen1"),
            ("category_combo_seen2", "combo\\nseen2"),
        ],
        tests=category_tests,
        pos_gap=0.74,
    )
    rows_c = make_rows(
        [
            ("cc_compartment_diverse", "compartment-\\ndiverse"),
            ("is_plasma_membrane_surface", "plasma membrane/\\nsurface"),
            ("is_cytosol_cytoplasm", "cytosol/\\ncytoplasm"),
        ],
        tests=feature_tests,
        pos_gap=0.78,
    )
    rows_d = make_rows(
        [("is_housekeeping_gene", "housekeeping\\ngene")],
        tests=None,
        pos_gap=0.74,
    )

    pdf = SimplePDF(width=840, height=315)
    stats = []
    stats += draw_panel(
        pdf,
        panel=(25, 20, 305, 275),
        title="scGPT Pearson correlation by perturbation category membership",
        rows=rows_b,
        ylabel=True,
        xlabel="Perturbation category",
        legend=False,
        panel_letter="B",
    )
    stats += draw_panel(
        pdf,
        panel=(335, 20, 315, 275),
        title="scGPT Pearson correlation by selected query feature membership",
        rows=rows_c,
        ylabel=True,
        xlabel="Query feature",
        legend=True,
        panel_letter="C",
    )
    stats += draw_panel(
        pdf,
        panel=(660, 20, 155, 275),
        title="scGPT Pearson correlation by housekeeping-gene membership",
        rows=rows_d,
        ylabel=True,
        xlabel="",
        legend=False,
        panel_letter="D",
    )
    pdf.save(OUT)
    pd.DataFrame(stats).to_csv(STATS_OUT, index=False)
    print(OUT.resolve())
    print(STATS_OUT.resolve())


if __name__ == "__main__":
    main()
