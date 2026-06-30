"""Publication plotting helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


IN_COLOR = "#b8cbd9"
OUT_COLOR = "#e8d9ad"
POINT_COLOR = "#2b83ba"
MAIN_EFFECT_COLOR = "#b7d7ee"
INTERACTION_COLOR = "#efb4bb"


def set_publication_style(font_size: int = 10) -> None:
    """Use a consistent Matplotlib/DejaVu Sans manuscript style."""

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": font_size,
            "axes.titlesize": font_size + 1,
            "axes.labelsize": font_size,
            "xtick.labelsize": font_size - 1,
            "ytick.labelsize": font_size - 1,
            "legend.fontsize": font_size - 1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figure(fig: plt.Figure, out_path: str | Path, dpi: int = 300) -> None:
    """Save a figure with parent directories created."""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")


def add_bracket(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y: float,
    text: str,
    height: float = 0.02,
    text_pad: float = 0.01,
    linewidth: float = 1.0,
) -> None:
    """Draw a simple significance bracket."""

    ax.plot([x0, x0, x1, x1], [y, y + height, y + height, y], color="black", lw=linewidth)
    ax.text((x0 + x1) / 2, y + height + text_pad, text, ha="center", va="bottom")
