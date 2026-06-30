from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


np.random.seed(17)
out = Path(__file__).with_name("systema_boxplot_layout_mock_v3.png")

features = [
    "Mito",
    "Nucleus /\nchromatin",
    "Nucleolus /\nbody",
    "RNP /\ntranslation",
    "Cytosol /\ncytoplasm",
    "Plasma\nmembrane",
    "Endomembrane /\nvesicle",
    "CC rich",
]

colors = {
    "match": "#BFC7CF",
    "nonctl": "#D6D6D6",
    "scgpt": "#ECECEC",
    "in": "#B9D2E3",
    "not": "#E8D8A8",
    "edge": "#222831",
    "median": "#C23B30",
    "text": "#1B2530",
}

fig, ax = plt.subplots(figsize=(15.8, 6.3), dpi=220)

data = []
positions = []
widths = []
facecolors = []

baseline_specs = [
    ("Matching\nmean", np.random.normal(0.38, 0.12, 95), colors["match"], "M"),
    ("Non-control\nmean", np.random.normal(0.47, 0.11, 95), colors["nonctl"], "N"),
    ("scGPT\noverall", np.random.normal(0.59, 0.10, 95), colors["scgpt"], "S"),
]

for i, (_, vals, color, _) in enumerate(baseline_specs, start=1):
    positions.append(float(i))
    widths.append(0.48)
    data.append(vals)
    facecolors.append(color)

feature_centers = []
start = 4.25
step = 0.94
for j, _feat in enumerate(features):
    center = start + j * step
    feature_centers.append(center)
    in_vals = np.random.normal(0.62 + 0.035 * np.sin(j), 0.09, np.random.randint(22, 48))
    not_vals = np.random.normal(0.55 + 0.025 * np.cos(j), 0.10, np.random.randint(45, 82))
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
    patch.set_alpha(0.96)

for x, vals, fc in zip(positions, data, facecolors):
    jitter = np.random.normal(0, 0.022, len(vals))
    point_color = (
        "#1f77b4"
        if fc == colors["in"]
        else "#7A642E"
        if fc == colors["not"]
        else "#565F69"
    )
    ax.scatter(
        np.full_like(vals, x) + jitter,
        vals,
        s=5,
        c=point_color,
        alpha=0.17,
        linewidths=0,
        zorder=2,
    )

# Reference labels above the first three boxes.
for xpos, (_label, _vals, _color, ref_code) in zip([1, 2, 3], baseline_specs):
    ax.text(
        xpos,
        1.02,
        ref_code,
        ha="center",
        va="bottom",
        fontsize=8.5,
        weight="bold",
        color=colors["text"],
    )

# Mock reference-vs-feature annotations: not in/out testing.
# Each feature group gets two columns of tests: scGPT In and scGPT Not.
# Rows M/N/S mean comparison against Matching mean, Non-control mean, scGPT overall.
row_y = [0.98, 0.925, 0.87]
row_labels = ["M", "N", "S"]
mock_patterns = [
    [("**", "0.007", "+0.41"), ("*", "0.031", "+0.28")],
    [("", "", ""), ("*", "0.044", "-0.24")],
    [("***", "6.2e-4", "+0.52"), ("", "", "")],
    [("*", "0.018", "+0.33"), ("**", "0.006", "+0.39")],
    [("", "", ""), ("", "", "")],
    [("**", "0.009", "+0.37"), ("*", "0.022", "+0.31")],
    [("*", "0.041", "+0.25"), ("", "", "")],
    [("**", "0.004", "+0.44"), ("*", "0.035", "+0.27")],
]

for j, center in enumerate(feature_centers):
    # short vertical guides from each feature box up to annotation band
    for x in [center - 0.16, center + 0.16]:
        ax.plot([x, x], [0.81, 0.84], color="#AEB7C0", lw=0.55, clip_on=False)

    for k, ref in enumerate(row_labels):
        # For the rough mock, show selected significant comparisons to references.
        in_pattern = mock_patterns[j][0] if k == (j % 3) else ("", "", "")
        not_pattern = mock_patterns[j][1] if k == ((j + 1) % 3) else ("", "", "")

        for x, pattern, color in [
            (center - 0.16, in_pattern, "#2F5F7F"),
            (center + 0.16, not_pattern, "#7A642E"),
        ]:
            stars, pval, rg = pattern
            if not stars:
                ax.text(x, row_y[k], f"{ref}: ns", ha="center", va="center", fontsize=4.9, color="#7A8490")
            else:
                ax.text(
                    x,
                    row_y[k],
                    f"{ref}: {stars}\np={pval}\nr_g={rg}",
                    ha="center",
                    va="center",
                    fontsize=4.65,
                    linespacing=0.86,
                    color=color,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.84, pad=0.12),
                )

# n labels for all boxes; the feature groups have separate in/not n.
for xpos, vals in zip([1, 2, 3], [spec[1] for spec in baseline_specs]):
    ax.text(
        xpos,
        -0.07,
        f"n={len(vals)}",
        ha="center",
        va="top",
        fontsize=6.1,
        color="#565F69",
        transform=ax.get_xaxis_transform(),
    )
for center in feature_centers:
    ax.text(
        center - 0.16,
        -0.07,
        "n=32",
        ha="center",
        va="top",
        fontsize=5.8,
        color="#2F5F7F",
        transform=ax.get_xaxis_transform(),
    )
    ax.text(
        center + 0.16,
        -0.07,
        "n=63",
        ha="center",
        va="top",
        fontsize=5.8,
        color="#7A642E",
        transform=ax.get_xaxis_transform(),
    )

ax.set_xlim(0.35, feature_centers[-1] + 0.55)
ax.set_ylim(-0.03, 1.11)
ax.set_ylabel("Metric value, e.g. Pearson correlation", fontsize=10)
ax.set_title(
    "Example single panel: reference methods vs scGPT feature-stratified boxes",
    loc="left",
    fontsize=13,
    weight="bold",
    pad=24,
)
ax.text(
    0.0,
    1.025,
    "Statistical tests compare each feature-stratified scGPT box to the reference distributions (M, N, S); no in-vs-not-in test is shown.",
    transform=ax.transAxes,
    ha="left",
    va="bottom",
    fontsize=9,
    color="#4C5967",
)

xticks = [1, 2, 3] + feature_centers
xticklabels = [spec[0] for spec in baseline_specs] + features
ax.set_xticks(xticks)
ax.set_xticklabels(xticklabels, fontsize=7.2)

ax.axvline(3.65, color="#B8C0C8", lw=0.8)
ax.text(
    2.0,
    -0.19,
    "Reference distributions",
    ha="center",
    va="top",
    fontsize=8,
    transform=ax.get_xaxis_transform(),
)
ax.text(
    np.mean([feature_centers[0], feature_centers[-1]]),
    -0.19,
    "scGPT feature-stratified boxes",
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
    Patch(facecolor=colors["match"], edgecolor=colors["edge"], label="M: matching mean"),
    Patch(facecolor=colors["nonctl"], edgecolor=colors["edge"], label="N: non-control mean"),
    Patch(facecolor=colors["scgpt"], edgecolor=colors["edge"], label="S: scGPT overall"),
    Patch(facecolor=colors["in"], edgecolor=colors["edge"], label="scGPT: in feature"),
    Patch(facecolor=colors["not"], edgecolor=colors["edge"], label="scGPT: not in feature"),
]
ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.0, 1.005), frameon=False, fontsize=7.4, ncol=5)

fig.tight_layout(rect=[0.01, 0.05, 0.995, 0.98])
fig.savefig(out, bbox_inches="tight")
print(out)
