from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


np.random.seed(7)
out = Path(__file__).with_name("systema_boxplot_layout_mock.png")

features = [
    "Mitochondrial",
    "Nucleus / chromatin",
    "Nucleolus / nuclear body",
    "RNP / translation",
    "Cytosol / cytoplasm",
    "Plasma membrane / surface",
]
base_methods = ["Matching\nmean", "Non-control\nmean", "scGPT\noverall"]

fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), dpi=220, sharey=True)
axes = axes.ravel()

colors = {
    "overall": "#D9D9D9",
    "in": "#B9D2E3",
    "not": "#E8D8A8",
    "edge": "#222831",
    "median": "#C23B30",
}

for ax, feat in zip(axes, features):
    matching = np.random.normal(0.42, 0.12, 75)
    nonctl = np.random.normal(0.49, 0.11, 75)
    scgpt = np.random.normal(0.60, 0.10, 75)
    scgpt_in = np.random.normal(0.66, 0.09, 28)
    scgpt_not = np.random.normal(0.57, 0.10, 47)

    positions = [1, 2, 3, 4 - 0.17, 4 + 0.17]
    data = [matching, nonctl, scgpt, scgpt_in, scgpt_not]
    facecolors = [
        colors["overall"],
        colors["overall"],
        colors["overall"],
        colors["in"],
        colors["not"],
    ]

    bp = ax.boxplot(
        data,
        positions=positions,
        widths=[0.46, 0.46, 0.46, 0.28, 0.28],
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=colors["median"], linewidth=1.1),
        boxprops=dict(linewidth=0.8, color=colors["edge"]),
        whiskerprops=dict(linewidth=0.75, color=colors["edge"]),
        capprops=dict(linewidth=0.75, color=colors["edge"]),
    )
    for patch, fc in zip(bp["boxes"], facecolors):
        patch.set_facecolor(fc)
        patch.set_alpha(0.95)

    for x, yvals, fc in zip(positions, data, facecolors):
        jitter = np.random.normal(0, 0.025, len(yvals))
        point_color = (
            "#1f77b4"
            if fc == colors["in"]
            else "#7A642E"
            if fc == colors["not"]
            else "#555555"
        )
        ax.scatter(
            np.full_like(yvals, x) + jitter,
            yvals,
            s=5,
            c=point_color,
            alpha=0.18,
            linewidths=0,
        )

    y = max(scgpt_in.max(), scgpt_not.max()) + 0.055
    h = 0.025
    x1, x2 = positions[3], positions[4]
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + h, y + h, y],
        color=colors["edge"],
        lw=0.8,
        clip_on=False,
    )
    ax.text(
        (x1 + x2) / 2,
        y + h + 0.01,
        "*\np=0.031\nr_g=+0.34",
        ha="center",
        va="bottom",
        fontsize=6.5,
        linespacing=0.9,
    )

    ax.text(
        positions[3],
        -0.06,
        "n=28",
        ha="center",
        va="top",
        fontsize=6.5,
        color="#2F5F7F",
        transform=ax.get_xaxis_transform(),
    )
    ax.text(
        positions[4],
        -0.06,
        "n=47",
        ha="center",
        va="top",
        fontsize=6.5,
        color="#7A642E",
        transform=ax.get_xaxis_transform(),
    )

    ax.set_title(feat, fontsize=10, weight="bold", pad=7)
    ax.set_xlim(0.45, 4.65)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(base_methods + ["scGPT\nby feature"], fontsize=8)
    ax.grid(axis="y", color="#E6E9ED", lw=0.7)
    ax.axhline(0, color="#C8CDD2", lw=0.7, zorder=0)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Metric value, e.g. Pearson correlation", fontsize=10)
axes[3].set_ylabel("Metric value, e.g. Pearson correlation", fontsize=10)

legend = [
    Patch(
        facecolor=colors["overall"],
        edgecolor=colors["edge"],
        label="Overall model distribution",
    ),
    Patch(facecolor=colors["in"], edgecolor=colors["edge"], label="scGPT: in feature"),
    Patch(
        facecolor=colors["not"],
        edgecolor=colors["edge"],
        label="scGPT: not in feature",
    ),
]
fig.legend(
    handles=legend,
    loc="upper right",
    bbox_to_anchor=(0.985, 0.99),
    frameon=False,
    fontsize=9,
)
fig.suptitle(
    "Example layout: baseline/model distributions plus feature-stratified scGPT only",
    x=0.02,
    y=0.99,
    ha="left",
    fontsize=14,
    weight="bold",
)
fig.text(
    0.02,
    0.94,
    "For each metric, the first three boxes are unstratified model baselines. Only the fourth x-axis group is split by feature membership.",
    ha="left",
    fontsize=9,
    color="#4C5967",
)
fig.tight_layout(rect=[0.02, 0.03, 0.98, 0.92], w_pad=1.8, h_pad=2.2)
fig.savefig(out, bbox_inches="tight")
print(out)
