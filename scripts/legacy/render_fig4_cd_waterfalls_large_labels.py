from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib import transforms


mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 1.2,
})


OUT_DIR = Path("fig4_shap_panel_rerenders")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RED = "#ff0051"
BLUE = "#008bfb"
GRID = "#e7e7e7"
GREY = "#9a9a9a"


def fmt_effect(value):
    if abs(value) < 0.005:
        return "+0" if value >= 0 else "\u22120"
    if abs(value) >= 0.095 and abs(value) < 0.105:
        return f"{value:+.1f}".replace("-", "\u2212")
    return f"{value:+.2f}".replace("-", "\u2212")


def item_parts(item):
    if len(item) == 2:
        label, effect = item
        display = fmt_effect(effect)
    else:
        label, effect, display = item
    return label, effect, display


def arrow_bar(ax, y, start, end, color, height=0.70):
    width = end - start
    if abs(width) < 1e-6:
        return
    x0, x1 = sorted([start, end])
    xr = ax.get_xlim()[1] - ax.get_xlim()[0]
    head = min(abs(width) * 0.45, xr * 0.010)
    if head <= 0:
        head = xr * 0.004

    if width > 0:
        pts = [
            (x0, y - height / 2),
            (x1 - head, y - height / 2),
            (x1, y),
            (x1 - head, y + height / 2),
            (x0, y + height / 2),
        ]
    else:
        pts = [
            (x1, y - height / 2),
            (x0 + head, y - height / 2),
            (x0, y),
            (x0 + head, y + height / 2),
            (x1, y + height / 2),
        ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor=color, lw=0))


def draw_waterfall(ax, label_ax, base, output, items, base_label, output_label):
    effects = [item_parts(item)[1] for item in items]
    current = output
    endpoints = [base, output]
    for item in items:
        _, effect, _ = item_parts(item)
        previous = current
        current -= effect
        endpoints.extend([previous, current])

    xmin = min(endpoints)
    xmax = max(endpoints)
    pad = max((xmax - xmin) * 0.20, 0.035)
    ax.set_xlim(xmin - pad, xmax + pad)

    n = len(items)
    ys = list(range(n))

    ax.axvline(output, color="#bdbdbd", lw=1.0, ls=(0, (1.2, 2.2)), zorder=0)
    ax.axvline(base, color="#d4d4d4", lw=1.0, ls=(0, (1.2, 2.2)), zorder=0)

    current = output
    for y, item in zip(ys, items):
        _, effect, display = item_parts(item)
        next_value = current - effect
        color = RED if effect >= 0 else BLUE
        arrow_bar(ax, y, next_value, current, color)

        text = display
        width = abs(current - next_value)
        xr = ax.get_xlim()[1] - ax.get_xlim()[0]
        if abs(effect) >= 0.04:
            tx = (current + next_value) / 2
            ax.text(tx, y, text, color="white", fontsize=10.8, fontweight="bold",
                    ha="center", va="center")
        else:
            if effect >= 0:
                tx = max(current, next_value) + xr * 0.010
                ha = "left"
            else:
                tx = min(current, next_value) - xr * 0.010
                ha = "right"
            ax.text(tx, y, text, color=color, fontsize=10.8, fontweight="bold",
                    ha=ha, va="center")
        current = next_value

    ax.set_yticks(ys)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.tick_params(axis="x", labelsize=12.5, length=4, width=1.0)
    ax.tick_params(axis="y", length=0)

    label_ax.set_ylim(ax.get_ylim())
    label_ax.set_xlim(0, 1)
    label_ax.axis("off")
    for y, item in zip(ys, items):
        label, _, _ = item_parts(item)
        label_ax.text(
            0.995,
            y,
            label,
            ha="right",
            va="center",
            fontsize=13.8,
            color="black",
            transform=label_ax.get_yaxis_transform(),
        )

    ax.grid(axis="y", color=GRID, ls=(0, (1.2, 3.2)), lw=0.8)
    ax.grid(axis="x", visible=False)

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_linewidth(1.2)

    blended = transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(output, 1.025, r"$f(x)$" + output_label, transform=blended, ha="center",
            va="bottom", fontsize=14.2, color="black")
    ax.plot([output, output], [1.005, 0.985], transform=blended,
            color="black", lw=1.0, clip_on=False)

    ax.text(base, -0.120, r"$E[f(X)]$" + base_label, transform=blended, ha="center",
            va="top", fontsize=13.2, color="black")


PANEL_C = [
    {
        "base": 0.54,
        "output": 0.715,
        "base_label": " = 0.54",
        "output_label": " = 0.715",
        "items": [
            ("120 = string_neighborhood_degree_sum_thr_0.9", 0.12, "+0.12"),
            ("0 = tf_target_count_sum_collectri", 0.08, "+0.08"),
            ("0 = category_unseen_single", 0.03, "+0.03"),
            ("1 = cc_rich", -0.03, "\u22120.03"),
            ("1 = is_endomembrane_vesicle", -0.02, "\u22120.02"),
            ("1 = is_cytosol_cytoplasm", 0.02, "+0.02"),
            ("0 = is_plasma_membrane_surface", -0.02, "\u22120.02"),
            ("1 = cc_compartment_diverse", -0.01, "\u22120.01"),
            ("0 = category_combo_seen1", -0.01, "\u22120.01"),
            ("0 = category_combo_seen2", 0.01, "+0.01"),
            ("0 = is_cytoskeleton_centrosome", 0.01, "+0.01"),
            ("7 other features", 0.00, "+0"),
        ],
    },
    {
        "base": 0.54,
        "output": 0.603,
        "base_label": " = 0.54",
        "output_label": " = 0.603",
        "items": [
            ("12 = string_neighborhood_degree_sum_thr_0.9", 0.08, "+0.08"),
            ("30 = tf_target_count_sum_collectri", 0.05, "+0.05"),
            ("1 = is_endomembrane_vesicle", -0.04, "\u22120.04"),
            ("1 = cc_rich", -0.03, "\u22120.03"),
            ("0 = is_plasma_membrane_surface", -0.03, "\u22120.03"),
            ("1 = is_cytosol_cytoplasm", 0.02, "+0.02"),
            ("0 = is_extracellular_matrix", 0.01, "+0.01"),
            ("0 = is_mitochondrial", 0.01, "+0.01"),
            ("1 = cc_compartment_diverse", -0.001, "\u22120"),
            ("0 = is_cytoskeleton_centrosome", 0.001, "+0"),
            ("1 = is_nucleus_chromatin", 0.001, "+0"),
            ("7 other features", -0.001, "\u22120"),
        ],
    },
    {
        "base": 0.54,
        "output": 0.672,
        "base_label": " = 0.54",
        "output_label": " = 0.672",
        "items": [
            ("33 = tf_target_count_sum_collectri", 0.15, "+0.15"),
            ("3 = string_neighborhood_degree_sum_thr_0.9", -0.10, "\u22120.1"),
            ("0 = is_cytosol_cytoplasm", -0.05, "\u22120.05"),
            ("0 = category_unseen_single", 0.04, "+0.04"),
            ("0 = cc_rich", 0.04, "+0.04"),
            ("0 = cc_compartment_diverse", 0.02, "+0.02"),
            ("0 = is_endomembrane_vesicle", 0.01, "+0.01"),
            ("0 = is_cytoskeleton_centrosome", 0.01, "+0.01"),
            ("0 = is_rnp_translation_complex", 0.01, "+0.01"),
            ("0 = is_extracellular_matrix", 0.001, "+0"),
            ("1 = category_combo_seen1", 0.001, "+0"),
            ("7 other features", -0.001, "\u22120"),
        ],
    },
    {
        "base": 0.54,
        "output": 0.342,
        "base_label": " = 0.54",
        "output_label": " = 0.342",
        "items": [
            ("340 = tf_target_count_sum_collectri", -0.19, "\u22120.19"),
            ("1 = cc_rich", -0.04, "\u22120.04"),
            ("1 = is_cytoskeleton_centrosome", -0.02, "\u22120.02"),
            ("0 = is_plasma_membrane_surface", -0.02, "\u22120.02"),
            ("59 = string_neighborhood_degree_sum_thr_0.9", 0.02, "+0.02"),
            ("0 = category_unseen_single", 0.01, "+0.01"),
            ("1 = is_cytosol_cytoplasm", 0.01, "+0.01"),
            ("0 = is_endomembrane_vesicle", 0.01, "+0.01"),
            ("1 = cc_compartment_diverse", -0.01, "\u22120.01"),
            ("1 = category_combo_seen1", 0.01, "+0.01"),
            ("0 = is_mitochondrial", 0.01, "+0.01"),
            ("7 other features", 0.01, "+0.01"),
        ],
    },
]

PANEL_D = [
    {
        "base": 0.544,
        "output": 0.677,
        "base_label": " = 0.544",
        "output_label": " = 0.677",
        "items": [
            ("0 = tf_target_count_sum_collectri", 0.08, "+0.08"),
            ("0 = category_unseen_single", 0.07, "+0.07"),
            ("1 = is_cytoskeleton_centrosome", -0.04, "\u22120.04"),
            ("1 = category_combo_seen1", 0.03, "+0.03"),
            ("1 = cc_rich", -0.03, "\u22120.03"),
            ("0 = is_plasma_membrane_surface", -0.03, "\u22120.03"),
            ("1 = is_cytosol_cytoplasm", 0.02, "+0.02"),
            ("1 = cc_compartment_diverse", -0.01, "\u22120.01"),
            ("29 = string_neighborhood_degree_sum_thr_0.9", 0.01, "+0.01"),
            ("1 = is_nucleus_chromatin", 0.01, "+0.01"),
            ("1 = is_nucleolus_nuclear_body", 0.001, "+0"),
            ("7 other features", 0.01, "+0.01"),
        ],
    },
    {
        "base": 0.544,
        "output": 0.530,
        "base_label": " = 0.544",
        "output_label": " = 0.53",
        "items": [
            ("1 = category_unseen_single", -0.10, "\u22120.1"),
            ("1 = is_cytoskeleton_centrosome", -0.05, "\u22120.05"),
            ("0 = cc_compartment_diverse", 0.04, "+0.04"),
            ("0 = tf_target_count_sum_collectri", 0.04, "+0.04"),
            ("0 = cc_rich", 0.03, "+0.03"),
            ("0 = is_nucleus_chromatin", 0.02, "+0.02"),
            ("0 = string_neighborhood_degree_sum_thr_0.9", -0.02, "\u22120.02"),
            ("0 = is_rnp_translation_complex", 0.01, "+0.01"),
            ("0 = is_plasma_membrane_surface", -0.01, "\u22120.01"),
            ("0 = is_extracellular_matrix", 0.01, "+0.01"),
            ("1 = is_cytosol_cytoplasm", 0.01, "+0.01"),
            ("7 other features", -0.001, "\u22120"),
        ],
    },
]


def render_panel(panel_data, out_name, figsize, label_width, plot_width, block_gap):
    fig = plt.figure(figsize=figsize)
    n = len(panel_data)
    fig_w, fig_h = figsize
    bottom = 0.19
    height = 0.70
    left_margin = 0.15
    block_width = label_width + plot_width + block_gap

    for i, spec in enumerate(panel_data):
        left = left_margin + i * block_width
        label_ax = fig.add_axes([
            left / fig_w,
            bottom,
            label_width / fig_w,
            height,
        ])
        ax = fig.add_axes([
            (left + label_width + 0.10) / fig_w,
            bottom,
            plot_width / fig_w,
            height,
        ])
        draw_waterfall(
            ax,
            label_ax,
            base=spec["base"],
            output=spec["output"],
            items=spec["items"],
            base_label=spec["base_label"],
            output_label=spec["output_label"],
        )
    pdf = OUT_DIR / out_name
    png = pdf.with_suffix(".png")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(pdf.resolve())
    print(png.resolve())


def main():
    render_panel(
        PANEL_C,
        "Fig4_panelC_SHAP_waterfalls_matched_label_size.pdf",
        figsize=(57.5, 5.8),
        label_width=8.7,
        plot_width=5.1,
        block_gap=0.55,
    )
    render_panel(
        PANEL_D,
        "Fig4_panelD_SHAP_waterfalls_matched_label_size.pdf",
        figsize=(28.8, 5.8),
        label_width=8.7,
        plot_width=5.1,
        block_gap=0.55,
    )


if __name__ == "__main__":
    main()
