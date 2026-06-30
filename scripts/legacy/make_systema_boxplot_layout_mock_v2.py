from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


np.random.seed(11)
out = Path(__file__).with_name("systema_boxplot_layout_mock_v2.png")

features = [
    "Mito",
    "Nucleus /\nchromatin",
    "Nucleolus /\nbody",
    "RNP /\ntranslation",
    "Cytosol /\ncytoplasm",
    "Plasma\nmembrane",
    "Endomembrane /\nvesicle",
    "CC rich",
    "Compartment\ndiverse",
]

colors = {
    "overall": "#D9D9D9",
    "in": "#B9D2E3",
    "not": "#E8D8A8",
    "edge": "#222831",
    "median": "#C23B30",
}

fig, ax = plt.subplots(figsize=(15.5, 5.2), dpi=220)

data = []
positions = []
widths = []
facecolors = []
labels = []

# First three unstratified reference distributions.
baseline_specs = [
    ("Matching\nmean", np.random.normal(0.38, 0.12, 95)),
    ("Non-control\nmean", np.random.normal(0.46, 0.11, 95)),
    ("scGPT\noverall", np.random.normal(0.58, 0.10, 95)),
]

for i, (label, vals) in enumerate(baseline_specs, start=1):
    labels.append(label)
    positions.append(float(i))
    widths.append(0.48)
    data.append(vals)
    facecolors.append(colors["overall"])

# Then each feature is represented by a paired scGPT-only in/out comparison.
feature_centers = []
start = 4.3
step = 0.88
for j, feat in enumerate(features):
    center = start + j * step
    feature_centers.append(center)
    in_vals = np.random.normal(0.61 + 0.04 * np.sin(j), 0.09, np.random.randint(22, 48))
    not_vals = np.random.normal(0.56 + 0.03 * np.cos(j), 0.10, np.random.randint(45, 82))
    for offset, vals, fc in [(-0.16, in_vals, colors["in"]), (0.16, not_vals, colors["not"])]:
        positions.append(center + offset)
        widths.append(0.25)
        data.append(vals)
        facecolors.append(fc)

bp = ax.boxplot(
    data,
    positions=positions,
    widths=widths,
    patch_artist=True,
    showfliers=False,
    medianprops=dict(color=colors["median"], linewidth=1.05),
    boxprops=dict(linewidth=0.8, color=colors["edge"]),
    whiskerprops=dict(linewidth=0.75, color=colors["edge"]),
    capprops=dict(linewidth=0.75, color=colors["edge"]),
)
for patch, fc in zip(bp["boxes"], facecolors):
    patch.set_facecolor(fc)
    patch.set_alpha(0.95)

for x, vals, fc in zip(positions, data, facecolors):
    jitter = np.random.normal(0, 0.022, len(vals))
    point_color = (
        "#1f77b4"
        if fc == colors["in"]
        else "#7A642E"
        if fc == colors["not"]
        else "#555555"
    )
    ax.scatter(
        np.full_like(vals, x) + jitter,
        vals,
        s=5,
        c=point_color,
        alpha=0.18,
        linewidths=0,
        zorder=2,
    )

# Significance brackets only over scGPT feature in/out pairs.
for j, center in enumerate(feature_centers):
    if j in {0, 2, 5, 8}:
        x1, x2 = center - 0.16, center + 0.16
        y = 0.86 + 0.035 * (j % 2)
        h = 0.018
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=colors["edge"], lw=0.75)
        ax.text(
            center,
            y + h + 0.008,
            "**\np=0.007\nr_g=+0.40",
            ha="center",
            va="bottom",
            fontsize=5.8,
            linespacing=0.86,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.15),
        )

# n labels only for feature-stratified scGPT boxes.
for j, center in enumerate(feature_centers):
    ax.text(
        center - 0.16,
        -0.065,
        "n=32",
        ha="center",
        va="top",
        fontsize=5.9,
        color="#2F5F7F",
        transform=ax.get_xaxis_transform(),
    )
    ax.text(
        center + 0.16,
        -0.065,
        "n=63",
        ha="center",
        va="top",
        fontsize=5.9,
        color="#7A642E",
        transform=ax.get_xaxis_transform(),
    )

ax.set_xlim(0.35, feature_centers[-1] + 0.55)
ax.set_ylim(-0.02, 1.03)
ax.set_ylabel("Metric value, e.g. Pearson correlation", fontsize=10)
ax.set_title(
    "Example single panel: one dataset, one metric",
    loc="left",
    fontsize=13,
    weight="bold",
    pad=20,
)
ax.text(
    0.0,
    1.02,
    "First three boxes are overall method distributions; feature groups are scGPT-only in/out comparisons.",
    transform=ax.transAxes,
    ha="left",
    va="bottom",
    fontsize=9,
    color="#4C5967",
)

xticks = [1, 2, 3] + feature_centers
xticklabels = [s[0] for s in baseline_specs] + features
ax.set_xticks(xticks)
ax.set_xticklabels(xticklabels, fontsize=7.4, rotation=0)

ax.axvline(3.65, color="#B8C0C8", lw=0.8)
ax.text(2.0, -0.17, "Overall reference methods", ha="center", va="top", fontsize=8, transform=ax.get_xaxis_transform())
ax.text(
    np.mean([feature_centers[0], feature_centers[-1]]),
    -0.17,
    "scGPT feature stratification",
    ha="center",
    va="top",
    fontsize=8,
    transform=ax.get_xaxis_transform(),
)

ax.grid(axis="y", color="#E6E9ED", lw=0.7)
ax.axhline(0, color="#C8CDD2", lw=0.7, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="y", labelsize=8)

legend = [
    Patch(facecolor=colors["overall"], edgecolor=colors["edge"], label="Overall distribution"),
    Patch(facecolor=colors["in"], edgecolor=colors["edge"], label="scGPT: in feature"),
    Patch(facecolor=colors["not"], edgecolor=colors["edge"], label="scGPT: not in feature"),
]
ax.legend(handles=legend, loc="upper right", frameon=False, fontsize=8)

fig.tight_layout(rect=[0.01, 0.05, 0.995, 0.98])
fig.savefig(out, bbox_inches="tight")
print(out)
