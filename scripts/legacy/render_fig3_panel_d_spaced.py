from __future__ import annotations

import base64
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


PANEL_C_UPDATED = Path("fig3_panel_c_pvalues/Fig3_with_panelC_pvalues.svg")
ORIGINAL_FIG3 = Path(
    "/Users/adityasriram/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "Park, HJ's files - C2S_GenAISHAP/figs/Fig3.svg"
)
OUT_DIR = Path("fig3_panel_d_spaced")
OUT_DIR.mkdir(exist_ok=True)


ROWS = [
    {
        "label": "Unseen single category",
        "estimate": -0.116,
        "low": -0.230,
        "high": -0.012,
        "kind": "Main effect",
    },
    {
        "label": "TF target count sum (CollecTRI)",
        "estimate": -0.101,
        "low": -0.203,
        "high": -0.026,
        "kind": "Main effect",
    },
    {
        "label": "TF target count sum (CollecTRI) x\nplasma membrane surface",
        "estimate": -0.068,
        "low": -0.147,
        "high": 0.000,
        "kind": "Interaction",
    },
    {
        "label": "Plasma membrane surface",
        "estimate": 0.050,
        "low": 0.000,
        "high": 0.108,
        "kind": "Main effect",
    },
    {
        "label": "Unseen single category x\nplasma membrane surface",
        "estimate": 0.032,
        "low": 0.000,
        "high": 0.137,
        "kind": "Interaction",
    },
]


COLORS = {"Main effect": "#b7d8f0", "Interaction": "#f3b8bb"}


def fmt_ci(row: dict) -> str:
    return f"{row['estimate']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}]"


def make_panel_d() -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    labels = [r["label"] for r in ROWS]
    estimates = np.array([r["estimate"] for r in ROWS], dtype=float)
    lows = np.array([r["low"] for r in ROWS], dtype=float)
    highs = np.array([r["high"] for r in ROWS], dtype=float)
    y = np.arange(len(ROWS))

    fig = plt.figure(figsize=(6.8, 3.65), dpi=600)
    grid = fig.add_gridspec(1, 2, width_ratios=[4.8, 1.75], wspace=0.05)
    ax = fig.add_subplot(grid[0, 0])
    ax_text = fig.add_subplot(grid[0, 1], sharey=ax)

    for i, row in enumerate(ROWS):
        ax.barh(
            y[i],
            row["estimate"],
            height=0.42,
            color=COLORS[row["kind"]],
            edgecolor="black",
            linewidth=0.9,
            zorder=2,
        )

    xerr = np.vstack([estimates - lows, highs - estimates])
    ax.errorbar(
        estimates,
        y,
        xerr=xerr,
        fmt="o",
        color="black",
        ecolor="black",
        elinewidth=1.1,
        capsize=4,
        markersize=3.4,
        zorder=3,
    )

    ax.axvline(0, color="0.25", linewidth=0.9, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(-0.25, 0.18)
    ax.set_xticks(np.arange(-0.25, 0.16, 0.05))
    ax.set_xlabel("Coefficient estimate")
    ax.set_title("Coefficient estimates with 95% CIs", pad=10)
    ax.grid(axis="x", color="0.86", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax_text.set_xlim(0, 1)
    ax_text.set_xticks([])
    ax_text.set_yticks(y)
    ax_text.tick_params(left=False, labelleft=False)
    for spine in ax_text.spines.values():
        spine.set_visible(False)
    ax_text.set_title("Estimate [95% CI]", loc="left", pad=10, fontweight="bold")

    for i, row in enumerate(ROWS):
        ax_text.text(
            0.0,
            y[i],
            fmt_ci(row),
            va="center",
            ha="left",
            fontsize=8,
            color="black",
        )

    legend_handles = [
        Patch(facecolor=COLORS["Main effect"], edgecolor="black", label="Main effect"),
        Patch(facecolor=COLORS["Interaction"], edgecolor="black", label="Interaction"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.49, 0.055),
        ncol=2,
        frameon=False,
        handlelength=1.7,
        columnspacing=2.8,
    )
    fig.text(
        0.02,
        0.015,
        "Note: x denotes an interaction term. Bars show point estimates; whiskers show 95% CIs.",
        ha="left",
        va="bottom",
        fontsize=7,
    )

    fig.subplots_adjust(left=0.30, right=0.98, top=0.84, bottom=0.23)
    return fig


def write_composite(panel_png: Path) -> Path:
    source = PANEL_C_UPDATED if PANEL_C_UPDATED.exists() else ORIGINAL_FIG3
    svg_text = source.read_text()
    encoded = base64.b64encode(panel_png.read_bytes()).decode("ascii")
    overlay = f"""
  <g id="panel-d-spaced-overlay">
    <rect x="570" y="392" width="430" height="268" fill="#ffffff"/>
    <text x="580" y="420" font-family="DejaVu Sans" font-size="28" font-weight="700" fill="#000000">D</text>
    <image x="586" y="397" width="410" height="252" preserveAspectRatio="xMidYMid meet" href="data:image/png;base64,{encoded}"/>
  </g>
"""
    out_svg = OUT_DIR / "Fig3_with_panelC_pvalues_panelD_spaced.svg"
    out_svg.write_text(svg_text.replace("</svg>", overlay + "\n</svg>"))
    return out_svg


def main() -> None:
    fig = make_panel_d()
    panel_svg = OUT_DIR / "Fig3_panelD_coefficient_estimates_spaced.svg"
    panel_pdf = OUT_DIR / "Fig3_panelD_coefficient_estimates_spaced.pdf"
    panel_png = OUT_DIR / "Fig3_panelD_coefficient_estimates_spaced.png"
    fig.savefig(panel_svg, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(panel_pdf, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(panel_png, dpi=700, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    composite_svg = write_composite(panel_png)
    print("Wrote:")
    for path in [panel_svg, panel_pdf, panel_png, composite_svg]:
        print(path.resolve())


if __name__ == "__main__":
    main()
