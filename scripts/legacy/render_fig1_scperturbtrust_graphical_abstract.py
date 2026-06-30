from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
    Wedge,
)


OUT_DIR = Path(__file__).resolve().parent / "fig1_scperturbtrust_graphical_abstract"
OUT_PDF = OUT_DIR / "Fig1_scPerturbTrust_graphical_abstract.pdf"
OUT_PNG = OUT_DIR / "Fig1_scPerturbTrust_graphical_abstract.png"
OUT_SVG = OUT_DIR / "Fig1_scPerturbTrust_graphical_abstract.svg"

INK = "#17202A"
MUTED = "#5B6775"
BLUE = "#2F61C9"
TEAL = "#149A9A"
PURPLE = "#7E55C7"
GREEN = "#2F8F46"
RED = "#E44949"
ORANGE = "#F28E2B"
YELLOW = "#F6C945"
LIGHT_BLUE = "#F4F8FF"
LIGHT_TEAL = "#F2FCFB"
LIGHT_PURPLE = "#F8F4FF"
LIGHT_GREEN = "#F4FBF4"
LIGHT_GRAY = "#F6F8FA"
GRID = "#D9DEE6"


def setup() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.9,
        }
    )


def wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False))


def rounded_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    edge: str,
    face: str,
    lw: float = 1.4,
    radius: float = 0.012,
    zorder: int = 1,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        linewidth=lw,
        edgecolor=edge,
        facecolor=face,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x1, y1, x2, y2, *, color=INK, lw=1.3, ms=10, rad=0.0, zorder=3):
    patch = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        shrinkA=2,
        shrinkB=2,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def text(ax, x, y, s, *, size=9, color=INK, weight="normal", ha="center", va="center", **kwargs):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kwargs)


def draw_cells_and_umap(ax, x, y, w, h) -> None:
    # Stylized cells
    cell_colors = ["#96C66E", "#7DB2E8", "#C78BC3", "#F28366", "#B8D48E"]
    coords = [
        (x + 0.12 * w, y + 0.68 * h),
        (x + 0.28 * w, y + 0.70 * h),
        (x + 0.18 * w, y + 0.50 * h),
        (x + 0.40 * w, y + 0.54 * h),
        (x + 0.28 * w, y + 0.40 * h),
    ]
    for (cx, cy), c in zip(coords, cell_colors):
        ax.add_patch(Circle((cx, cy), 0.055 * w, facecolor=c, edgecolor="#6B6B6B", lw=0.9))
        ax.add_patch(Circle((cx - 0.012 * w, cy + 0.010 * h), 0.020 * w, facecolor="#8E6D92", edgecolor="none"))

    # Mini embedding
    rng = np.random.default_rng(13)
    centers = np.array([[0.64, 0.66], [0.82, 0.63], [0.73, 0.42], [0.90, 0.39]])
    colors = ["#8B5CF6", "#17AFC4", "#F04444", "#55A84F"]
    for center, color in zip(centers, colors):
        pts = rng.normal(center, [0.035, 0.040], size=(45, 2))
        ax.scatter(x + pts[:, 0] * w, y + pts[:, 1] * h, s=3.2, c=color, alpha=0.85, linewidths=0)


def draw_heatmap(ax, x, y, w, h) -> None:
    rng = np.random.default_rng(5)
    mat = rng.normal(size=(5, 9))
    mat = np.clip(mat, -1.8, 1.8)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("delta", ["#3B7FC4", "#F4F2EF", "#EF6A5A"])
    ax.imshow(mat, extent=(x, x + w, y, y + h), cmap=cmap, vmin=-1.8, vmax=1.8, aspect="auto", zorder=2)
    for i in range(1, 5):
        ax.plot([x, x + w], [y + i * h / 5, y + i * h / 5], color="white", lw=0.45, zorder=3)
    for j in range(1, 9):
        ax.plot([x + j * w / 9, x + j * w / 9], [y, y + h], color="white", lw=0.45, zorder=3)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#6E7884", lw=0.8, zorder=4))
    # color strip
    grad = np.linspace(0, 1, 80).reshape(-1, 1)
    ax.imshow(grad, extent=(x + w + 0.018, x + w + 0.030, y, y + h), cmap="RdYlGn_r", aspect="auto", zorder=2)
    ax.add_patch(Rectangle((x + w + 0.018, y), 0.012, h, fill=False, edgecolor="#6E7884", lw=0.6))


def draw_exposure_card(ax, x, y, w, h) -> None:
    text(ax, x + w / 2, y + h - 0.035, "Prior model exposure", size=8.2, weight="bold")
    labels = [("unseen\nsingle", 0), ("combo\nseen0", 0), ("combo\nseen1", 1), ("combo\nseen2", 2)]
    xs = np.linspace(x + 0.13 * w, x + 0.87 * w, len(labels))
    for (label, seen_count), cx in zip(labels, xs):
        cy = y + 0.44 * h
        if seen_count == 0:
            fill = "#DDD7F5"
            edge = PURPLE
        elif seen_count == 1:
            fill = "#D9F3F0"
            edge = TEAL
        else:
            fill = "#DDF3DF"
            edge = GREEN
        ax.add_patch(Circle((cx - 0.012 * w, cy), 0.033 * w, facecolor=fill, edgecolor=edge, lw=1.0))
        if "combo" in label:
            ax.add_patch(Circle((cx + 0.030 * w, cy), 0.033 * w, facecolor=fill, edgecolor=edge, lw=1.0))
            ax.plot([cx + 0.004 * w, cx + 0.014 * w], [cy, cy], color=edge, lw=1.0)
        text(ax, cx, y + 0.16 * h, label, size=6.3, color=MUTED)
        text(ax, cx, y + 0.72 * h, f"{seen_count}/2" if "combo" in label else "0/1", size=6.2, color=edge, weight="bold")


def draw_localization_card(ax, x, y, w, h) -> None:
    text(ax, x + w / 2, y + h - 0.035, "GO-C cellular component", size=8.2, weight="bold")
    cx = x + 0.50 * w
    cy = y + 0.45 * h
    ax.add_patch(Circle((cx, cy), 0.12 * w, facecolor="#F8FBFF", edgecolor="#8FA4BD", lw=1.0))
    ax.add_patch(Circle((cx + 0.035 * w, cy), 0.043 * w, facecolor="#C7B6E8", edgecolor=PURPLE, lw=0.9))
    ax.add_patch(Circle((cx - 0.082 * w, cy - 0.010 * h), 0.035 * w, facecolor="#67C6BF", edgecolor=TEAL, lw=0.9))
    ax.add_patch(Rectangle((cx + 0.085 * w, cy - 0.050 * h), 0.025 * w, 0.10 * h, facecolor="#EF8B66", edgecolor=ORANGE, lw=0.8))
    text(ax, x + 0.23 * w, y + 0.14 * h, "cytosol", size=6.3, color=TEAL, weight="bold")
    text(ax, x + 0.55 * w, y + 0.14 * h, "nucleus", size=6.3, color=PURPLE, weight="bold")
    text(ax, x + 0.82 * w, y + 0.14 * h, "surface", size=6.3, color=ORANGE, weight="bold")


def draw_network_card(ax, x, y, w, h) -> None:
    text(ax, x + w / 2, y + h - 0.035, "Network / regulatory context", size=8.2, weight="bold")
    # STRING-like network
    rng = np.random.default_rng(42)
    pts = np.array(
        [
            [0.22, 0.55],
            [0.36, 0.75],
            [0.52, 0.62],
            [0.70, 0.72],
            [0.78, 0.45],
            [0.58, 0.30],
            [0.34, 0.32],
        ]
    )
    pts[:, 0] = x + pts[:, 0] * w
    pts[:, 1] = y + pts[:, 1] * h
    edges = [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4), (2, 5), (5, 6), (0, 6), (1, 5)]
    for i, j in edges:
        ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]], color="#8F78C8", lw=0.75, alpha=0.85)
    for px, py in pts:
        ax.add_patch(Circle((px, py), 0.021 * w, facecolor="#E4DDF7", edgecolor=PURPLE, lw=0.9))
    # TF target fan
    tf = (x + 0.78 * w, y + 0.76 * h)
    targets = [(x + (0.66 + 0.10 * rng.random()) * w, y + (0.45 + 0.18 * rng.random()) * h) for _ in range(5)]
    for tx, ty in targets:
        ax.plot([tf[0], tx], [tf[1], ty], color=TEAL, lw=0.7)
        ax.add_patch(Circle((tx, ty), 0.012 * w, facecolor="#CFEDEA", edgecolor=TEAL, lw=0.6))
    ax.add_patch(Circle(tf, 0.018 * w, facecolor="#BCEDE9", edgecolor=TEAL, lw=0.9))
    text(ax, x + 0.32 * w, y + 0.11 * h, "STRING degree", size=6.3, color=PURPLE, weight="bold")
    text(ax, x + 0.72 * w, y + 0.11 * h, "CollecTRI TF targets", size=6.3, color=TEAL, weight="bold")


def draw_annotation_card(ax, x, y, w, h) -> None:
    text(ax, x + w / 2, y + h - 0.034, "Expression and annotation breadth", size=8.0, weight="bold")
    bars = [0.25, 0.52, 0.42, 0.74]
    labels = ["expr.", "cc_rich", "cc_div.", "HK"]
    for i, (bar, label) in enumerate(zip(bars, labels)):
        bx = x + (0.17 + 0.20 * i) * w
        by = y + 0.24 * h
        ax.add_patch(Rectangle((bx, by), 0.055 * w, 0.48 * h, facecolor="#EEF2F7", edgecolor="#9AA7B6", lw=0.7))
        ax.add_patch(Rectangle((bx, by), 0.055 * w, 0.48 * h * bar, facecolor="#B9D7F0", edgecolor="none"))
        text(ax, bx + 0.027 * w, y + 0.13 * h, label, size=5.8, color=MUTED)


def draw_ai_chip(ax, x, y, w, h, label: str) -> None:
    rounded_box(ax, x, y, w, h, edge="#8FA4BD", face="#FFFFFF", lw=1.0, radius=0.010)
    # Circuit motif
    cx, cy = x + 0.28 * w, y + 0.52 * h
    ax.add_patch(Rectangle((cx - 0.040 * w, cy - 0.040 * h), 0.080 * w, 0.080 * h, facecolor="#F4FAFF", edgecolor="#2C7FB8", lw=0.9))
    text(ax, cx, cy, "AI", size=6.0, color="#2C7FB8", weight="bold")
    for ang in np.linspace(0, 2 * np.pi, 9, endpoint=False):
        x1 = cx + np.cos(ang) * 0.050 * w
        y1 = cy + np.sin(ang) * 0.050 * h
        x2 = cx + np.cos(ang) * 0.075 * w
        y2 = cy + np.sin(ang) * 0.075 * h
        ax.plot([x1, x2], [y1, y2], color="#2C7FB8", lw=0.6)
    text(ax, x + 0.62 * w, y + 0.52 * h, label, size=8.0, weight="bold", ha="center")


def draw_gauge(ax, x, y, w, h) -> None:
    center = (x + 0.50 * w, y + 0.30 * h)
    radius = 0.32 * w
    colors = [RED, ORANGE, YELLOW, "#5BBE63", GREEN]
    for i, c in enumerate(colors):
        theta1 = 180 - i * 36
        theta2 = theta1 - 30
        ax.add_patch(Wedge(center, radius, theta2, theta1, width=0.06 * w, facecolor=c, edgecolor="white", lw=0.9))
    needle_angle = np.deg2rad(28)
    nx = center[0] + radius * 0.80 * np.cos(needle_angle)
    ny = center[1] + radius * 0.80 * np.sin(needle_angle)
    ax.plot([center[0], nx], [center[1], ny], color="#333333", lw=2.2, solid_capstyle="round")
    ax.add_patch(Circle(center, 0.028 * w, color="#333333"))
    text(ax, x + 0.17 * w, y + 0.11 * h, "lower", size=5.8, color=MUTED)
    text(ax, x + 0.83 * w, y + 0.11 * h, "higher", size=5.8, color=MUTED)


def draw_prediction_scatter(ax, x, y, w, h) -> None:
    rng = np.random.default_rng(2)
    xv = rng.uniform(0.12, 0.88, 45)
    yv = 0.25 + 0.62 * xv + rng.normal(0, 0.11, len(xv))
    yv = np.clip(yv, 0.08, 0.92)
    ax.plot([x + 0.08 * w, x + 0.92 * w], [y + 0.08 * h, y + 0.92 * h], color="#30343B", lw=0.8)
    ax.scatter(x + xv * w, y + yv * h, s=7, color="#3C78D8", alpha=0.7, linewidths=0)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#BFC7D2", lw=0.7))
    text(ax, x + 0.50 * w, y - 0.016, "observed performance", size=5.7, color=MUTED)
    text(ax, x - 0.020, y + 0.50 * h, "predicted", size=5.7, color=MUTED, rotation=90)


def draw_beeswarm(ax, x, y, w, h) -> None:
    rng = np.random.default_rng(33)
    labels = ["Exposure", "TF burden", "GO-C", "STRING", "cc breadth"]
    for i, lab in enumerate(labels):
        yy = y + h * (0.84 - i * 0.17)
        vals = rng.normal(0, 0.22, 34) + (0.18 if i in [1, 2] else 0)
        jit = rng.normal(0, 0.014, len(vals))
        colors = np.where(vals >= 0, "#E83E73", "#3B82F6")
        ax.scatter(x + w * (0.50 + vals * 0.55), yy + jit, s=6, color=colors, alpha=0.76, linewidths=0)
        text(ax, x - 0.005, yy, lab, size=5.8, color=MUTED, ha="right")
    ax.plot([x + 0.50 * w, x + 0.50 * w], [y + 0.06 * h, y + 0.95 * h], color="#B4B9C2", lw=0.7, ls="--")
    ax.plot([x + 0.04 * w, x + 0.96 * w], [y + 0.045 * h, y + 0.045 * h], color="#6C737D", lw=0.75)
    text(ax, x + 0.50 * w, y - 0.010, "SHAP value", size=5.8, color=MUTED)


def draw_waterfall(ax, x, y, w, h) -> None:
    features = ["base", "exposure", "GO-C", "TF", "STRING", "final"]
    vals = [0.0, -0.10, 0.08, -0.06, 0.05, 0.0]
    cur = 0.50
    text(ax, x + 0.05 * w, y + 0.90 * h, "base", size=5.6, color=MUTED, ha="left")
    for i, dv in enumerate(vals[1:-1]):
        xx = x + (0.17 + i * 0.18) * w
        yy = y + cur * h
        nh = dv * h
        color = "#E83E73" if dv > 0 else "#4A90D9"
        ax.add_patch(Rectangle((xx, yy), 0.13 * w, nh, facecolor=color, edgecolor="none", alpha=0.9))
        text(ax, xx + 0.065 * w, yy + nh + (0.010 if dv > 0 else -0.012), f"{dv:+.2f}", size=5.5, color=MUTED)
        cur += dv
    ax.plot([x + 0.03 * w, x + 0.94 * w], [y + 0.18 * h, y + 0.18 * h], color="#6C737D", lw=0.75)
    arrow(ax, x + 0.03 * w, y + 0.18 * h, x + 0.97 * w, y + 0.18 * h, color="#6C737D", lw=0.75, ms=7)
    text(ax, x + 0.84 * w, y + 0.08 * h, "final", size=5.6, color=MUTED)


def draw_use_card(ax, x, y, w, h, title: str, kind: str) -> None:
    rounded_box(ax, x, y, w, h, edge="#72BE7B", face="#FBFFFB", lw=1.0, radius=0.010)
    text(ax, x + w / 2, y + h - 0.040, title, size=8.0, weight="bold")
    if kind == "prioritize":
        # funnel + high/low dots
        ax.add_patch(Polygon(
            [
                (x + 0.18 * w, y + 0.54 * h),
                (x + 0.52 * w, y + 0.54 * h),
                (x + 0.41 * w, y + 0.32 * h),
                (x + 0.41 * w, y + 0.20 * h),
                (x + 0.31 * w, y + 0.20 * h),
                (x + 0.31 * w, y + 0.32 * h),
            ],
            closed=True,
            facecolor="#D8F0CF",
            edgecolor="#6EA963",
            lw=1.0,
        ))
        for i in range(6):
            ax.add_patch(Circle((x + (0.18 + i * 0.055) * w, y + 0.60 * h), 0.014 * w, color="#9A9A9A"))
        for i, c in enumerate(["#5ABE5C", "#5ABE5C", RED]):
            ax.add_patch(Circle((x + 0.80 * w, y + (0.60 - i * 0.16) * h), 0.040 * w, facecolor=c, edgecolor="#4C8B4A", lw=0.8))
        arrow(ax, x + 0.56 * w, y + 0.40 * h, x + 0.72 * w, y + 0.40 * h, color="#626A73", lw=1.0, ms=8)
    elif kind == "weight":
        # scales
        ax.plot([x + 0.28 * w, x + 0.70 * w], [y + 0.46 * h, y + 0.46 * h], color="#60666F", lw=1.3)
        ax.plot([x + 0.49 * w, x + 0.49 * w], [y + 0.26 * h, y + 0.62 * h], color="#60666F", lw=1.3)
        ax.add_patch(Circle((x + 0.49 * w, y + 0.46 * h), 0.017 * w, color="#60666F"))
        ax.add_patch(Polygon([(x + 0.28 * w, y + 0.44 * h), (x + 0.20 * w, y + 0.28 * h), (x + 0.36 * w, y + 0.28 * h)], closed=True, fill=False, edgecolor="#60666F", lw=1.0))
        ax.add_patch(Polygon([(x + 0.70 * w, y + 0.44 * h), (x + 0.62 * w, y + 0.32 * h), (x + 0.78 * w, y + 0.32 * h)], closed=True, facecolor="#D8F0CF", edgecolor="#60666F", lw=1.0))
    else:
        # warning + validation list
        ax.add_patch(Polygon([(x + 0.30 * w, y + 0.24 * h), (x + 0.47 * w, y + 0.62 * h), (x + 0.64 * w, y + 0.24 * h)], closed=True, fill=False, edgecolor=RED, lw=1.8))
        text(ax, x + 0.47 * w, y + 0.34 * h, "!", size=18, color=RED, weight="bold")
        rounded_box(ax, x + 0.70 * w, y + 0.26 * h, 0.18 * w, 0.30 * h, edge="#4AA15A", face="#FFFFFF", lw=1.0, radius=0.006)
        for j in range(3):
            text(ax, x + 0.74 * w, y + (0.48 - 0.08 * j) * h, "✓", size=7.0, color="#4AA15A", weight="bold")
            ax.plot([x + 0.79 * w, x + 0.85 * w], [y + (0.48 - 0.08 * j) * h, y + (0.48 - 0.08 * j) * h], color="#9BA6B2", lw=0.8)


def main() -> None:
    setup()
    OUT_DIR.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(17.2, 9.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Panel label
    text(ax, 0.018, 0.975, "A", size=18, weight="bold", color="#123B63", ha="left")

    # Main panels
    left = (0.025, 0.060, 0.185, 0.875)
    feat = (0.240, 0.060, 0.205, 0.875)
    model = (0.455, 0.060, 0.180, 0.875)
    explain = (0.645, 0.060, 0.150, 0.875)
    use = (0.815, 0.060, 0.160, 0.875)

    rounded_box(ax, *left, edge=BLUE, face="#FFFFFF", lw=1.5, radius=0.012)
    rounded_box(ax, *feat, edge=TEAL, face="#FFFFFF", lw=1.5, radius=0.012)
    rounded_box(ax, *model, edge=PURPLE, face="#FFFFFF", lw=1.5, radius=0.012)
    rounded_box(ax, *explain, edge=BLUE, face="#FFFFFF", lw=1.5, radius=0.012)
    rounded_box(ax, *use, edge=GREEN, face="#FFFFFF", lw=1.5, radius=0.012)

    # Overall central method name
    rounded_box(ax, 0.230, 0.038, 0.575, 0.902, edge="#111111", face="none", lw=1.4, radius=0.016, zorder=0)
    text(ax, 0.518, 0.965, "ScPerturbTrust", size=15, weight="bold", color=INK)

    # Left panel: perturbation prediction
    x, y, w, h = left
    text(ax, x + w / 2, y + h - 0.035, "Perturbation query\nand model prediction", size=9.8, weight="bold", color=BLUE)
    text(ax, x + w / 2, y + h - 0.092, "GEARS-processed Norman Perturb-seq", size=7.3, weight="bold")
    draw_cells_and_umap(ax, x + 0.035 * w, y + 0.640 * h, 0.930 * w, 0.215 * h)
    arrow(ax, x + w / 2, y + 0.640 * h, x + w / 2, y + 0.565 * h, color=INK, lw=1.0, ms=8)
    rounded_box(ax, x + 0.070 * w, y + 0.505 * h, 0.860 * w, 0.095 * h, edge="#7AA3E8", face="#F7FAFF", lw=0.9, radius=0.006)
    text(ax, x + w / 2, y + 0.552 * h, "Target perturbation\n(e.g., single gene or gene pair)", size=7.3)
    arrow(ax, x + w / 2, y + 0.505 * h, x + w / 2, y + 0.438 * h, color=INK, lw=1.0, ms=8)
    draw_ai_chip(ax, x + 0.105 * w, y + 0.338 * h, 0.790 * w, 0.090 * h, "fine-tuned\nscGPT")
    arrow(ax, x + w / 2, y + 0.338 * h, x + w / 2, y + 0.274 * h, color=INK, lw=1.0, ms=8)
    text(ax, x + w / 2, y + 0.240 * h, "Predicted transcriptional response", size=7.7, weight="bold")
    draw_heatmap(ax, x + 0.125 * w, y + 0.085 * h, 0.620 * w, 0.115 * h)
    text(ax, x + 0.435 * w, y + 0.050 * h, "genes × cells", size=6.6, color=MUTED)
    text(ax, x + 0.895 * w, y + 0.150 * h, "high", size=6.0, color=MUTED)
    text(ax, x + 0.895 * w, y + 0.090 * h, "low", size=6.0, color=MUTED)

    # Arrows into ScPerturbTrust
    arrow(ax, x + w, y + 0.790 * h, feat[0], y + 0.790 * h, color=INK, lw=1.1, ms=9)

    # Feature panel
    x, y, w, h = feat
    ax.add_patch(Circle((x + 0.070 * w, y + h - 0.054), 0.013, facecolor=TEAL, edgecolor="none", zorder=4))
    text(ax, x + 0.070 * w, y + h - 0.054, "1", size=8.5, weight="bold", color="white", zorder=5)
    text(ax, x + 0.56 * w, y + h - 0.054, "Assemble query-level determinants", size=7.8, color=TEAL, weight="bold")
    card_x = x + 0.055 * w
    card_w = 0.890 * w
    card_h = 0.170 * h
    gap = 0.026 * h
    cards = [
        (y + 0.690 * h, draw_exposure_card),
        (y + 0.493 * h, draw_localization_card),
        (y + 0.296 * h, draw_network_card),
        (y + 0.099 * h, draw_annotation_card),
    ]
    for cy, func in cards:
        rounded_box(ax, card_x, cy, card_w, card_h, edge="#4ABDB7", face=LIGHT_TEAL, lw=0.9, radius=0.008)
        func(ax, card_x, cy, card_w, card_h)

    # Model panel
    x, y, w, h = model
    ax.add_patch(Circle((x + 0.070 * w, y + h - 0.054), 0.013, facecolor=PURPLE, edgecolor="none", zorder=4))
    text(ax, x + 0.070 * w, y + h - 0.054, "2", size=8.5, weight="bold", color="white", zorder=5)
    text(ax, x + 0.56 * w, y + h - 0.054, "Predict perturbation reliability", size=7.8, color=PURPLE, weight="bold")
    rounded_box(ax, x + 0.100 * w, y + 0.650 * h, 0.800 * w, 0.170 * h, edge=PURPLE, face=LIGHT_PURPLE, lw=1.0, radius=0.010)
    text(ax, x + 0.500 * w, y + 0.770 * h, "Reliability model", size=9.0, weight="bold")
    text(ax, x + 0.500 * w, y + 0.720 * h, "features → predicted z(Pearson R)", size=6.8, color=MUTED)
    text(ax, x + 0.500 * w, y + 0.680 * h, "main effects + interactions", size=6.6, color=PURPLE, weight="bold")
    arrow(ax, feat[0] + feat[2], y + 0.730 * h, x + 0.100 * w, y + 0.730 * h, color=TEAL, lw=1.1, ms=8)
    arrow(ax, x + 0.500 * w, y + 0.650 * h, x + 0.500 * w, y + 0.560 * h, color=INK, lw=1.0, ms=8)
    text(ax, x + 0.500 * w, y + 0.535 * h, "Reliability score", size=9.0, weight="bold")
    draw_gauge(ax, x + 0.170 * w, y + 0.382 * h, 0.660 * w, 0.140 * h)
    text(ax, x + 0.500 * w, y + 0.355 * h, "Evaluated against observed\nΔ-expression performance", size=7.0, color=MUTED)
    draw_prediction_scatter(ax, x + 0.200 * w, y + 0.115 * h, 0.610 * w, 0.155 * h)

    # Explain panel
    x, y, w, h = explain
    ax.add_patch(Circle((x + 0.085 * w, y + h - 0.054), 0.013, facecolor=BLUE, edgecolor="none", zorder=4))
    text(ax, x + 0.085 * w, y + h - 0.054, "3", size=8.5, weight="bold", color="white", zorder=5)
    text(ax, x + 0.60 * w, y + h - 0.054, "Explain reliable vs.\nunreliable predictions", size=7.5, color=BLUE, weight="bold")
    text(ax, x + 0.500 * w, y + 0.795 * h, "Signed feature contributions", size=8.0, weight="bold")
    rounded_box(ax, x + 0.115 * w, y + 0.545 * h, 0.770 * w, 0.205 * h, edge="#B9C7DD", face="#FFFFFF", lw=0.7, radius=0.006)
    text(ax, x + 0.500 * w, y + 0.735 * h, "global attribution", size=6.8, color=MUTED)
    draw_beeswarm(ax, x + 0.240 * w, y + 0.565 * h, 0.570 * w, 0.145 * h)
    rounded_box(ax, x + 0.115 * w, y + 0.302 * h, 0.770 * w, 0.185 * h, edge="#B9C7DD", face="#FFFFFF", lw=0.7, radius=0.006)
    text(ax, x + 0.500 * w, y + 0.475 * h, "per-query decomposition", size=6.8, color=MUTED)
    draw_waterfall(ax, x + 0.170 * w, y + 0.318 * h, 0.690 * w, 0.130 * h)
    rounded_box(ax, x + 0.115 * w, y + 0.105 * h, 0.770 * w, 0.125 * h, edge="#B9C7DD", face="#FFFFFF", lw=0.7, radius=0.006)
    text(ax, x + 0.500 * w, y + 0.183 * h, "context-dependent interactions", size=7.0, color=MUTED)
    rng = np.random.default_rng(11)
    xx = np.r_[rng.normal(0.32, 0.05, 20), rng.normal(0.70, 0.06, 20)]
    yy = np.r_[rng.normal(0.50, 0.10, 20), rng.normal(0.52, 0.16, 20)]
    cc = ["#1286E8"] * 20 + ["#E83E73"] * 20
    ax.scatter(x + (0.18 + 0.62 * xx) * w, y + (0.110 + 0.090 * yy) * h, s=5, c=cc, alpha=0.85, linewidths=0)
    ax.plot([x + 0.170 * w, x + 0.840 * w], [y + 0.150 * h, y + 0.150 * h], color="#8D97A5", lw=0.6)

    arrow(ax, model[0] + model[2], model[1] + 0.735 * model[3], explain[0], model[1] + 0.735 * model[3], color=INK, lw=1.1, ms=9)
    arrow(ax, explain[0] + explain[2], explain[1] + 0.735 * explain[3], use[0], explain[1] + 0.735 * explain[3], color=INK, lw=1.1, ms=9)

    # Use panel
    x, y, w, h = use
    text(ax, x + w / 2, y + h - 0.050, "Reliability-aware use", size=9.8, color=GREEN, weight="bold")
    draw_use_card(ax, x + 0.060 * w, y + 0.670 * h, 0.880 * w, 0.190 * h, "Prioritize high-reliability\nperturbations", "prioritize")
    draw_use_card(ax, x + 0.060 * w, y + 0.410 * h, 0.880 * w, 0.170 * h, "Weight downstream\nanalyses", "weight")
    draw_use_card(ax, x + 0.060 * w, y + 0.115 * h, 0.880 * w, 0.195 * h, "Flag low-reliability\nqueries for validation", "flag")
    rounded_box(ax, x + 0.080 * w, y + 0.015 * h, 0.840 * w, 0.055 * h, edge="#B9D9C1", face=LIGHT_GREEN, lw=0.8, radius=0.006)
    text(ax, x + 0.500 * w, y + 0.043 * h, "Orthogonal validation:\nJurkat C2S", size=5.8, color=GREEN, weight="bold")

    # Caption cue along bottom of center
    text(
        ax,
        0.518,
        0.020,
        "Query-level features are used to predict and interpret when single-cell foundation-model perturbation predictions are trustworthy.",
        size=7.2,
        color=MUTED,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    fig.savefig(OUT_SVG, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT_PDF}")
    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_SVG}")


if __name__ == "__main__":
    main()
