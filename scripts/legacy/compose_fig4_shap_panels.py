from pathlib import Path

from pypdf import PdfReader, PdfWriter, Transformation
from pypdf._page import PageObject


SOURCE_DIR = Path("/Users/adityasriram/Documents/AIM3/FIG1-2-3-AIM3-paper1")
OUT_DIR = Path("fig4_shap_panel_rerenders")


PANEL_C_FILES = [
    SOURCE_DIR / "FIG3_waterfall_plot_tf_group_zero.pdf",
    SOURCE_DIR / "FIG3_waterfall_plot_tf_group_low.pdf",
    SOURCE_DIR / "FIG3_waterfall_plot_tf_group_medium.pdf",
    SOURCE_DIR / "FIG3_waterfall_plot_tf_group_high.pdf",
]

PANEL_D_FILES = [
    SOURCE_DIR / "FIG3_waterfall_plot_unseen_single_no.pdf",
    SOURCE_DIR / "FIG3_waterfall_plot_unseen_single_yes.pdf",
]


def _read_first_page(path: Path):
    reader = PdfReader(str(path))
    return reader.pages[0]


def compose_row(input_paths, output_path, scale=1.18, gap=26, margin=24):
    pages = [_read_first_page(path) for path in input_paths]
    widths = [float(page.mediabox.width) for page in pages]
    heights = [float(page.mediabox.height) for page in pages]

    page_width = margin * 2 + sum(w * scale for w in widths) + gap * (len(pages) - 1)
    page_height = margin * 2 + max(h * scale for h in heights)

    output_page = PageObject.create_blank_page(width=page_width, height=page_height)

    x = margin
    for page, width, height in zip(pages, widths, heights):
        y = margin + (page_height - 2 * margin - height * scale) / 2
        transform = Transformation().scale(scale).translate(x, y)
        output_page.merge_transformed_page(page, transform)
        x += width * scale + gap

    writer = PdfWriter()
    writer.add_page(output_page)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        writer.write(handle)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    compose_row(
        PANEL_C_FILES,
        OUT_DIR / "Fig4_panelC_SHAP_waterfalls_larger_font.pdf",
        scale=1.38,
        gap=34,
        margin=20,
    )
    compose_row(
        PANEL_D_FILES,
        OUT_DIR / "Fig4_panelD_SHAP_waterfalls_larger_font.pdf",
        scale=1.40,
        gap=40,
        margin=20,
    )

    for path in sorted(OUT_DIR.glob("*.pdf")):
        print(path.resolve())


if __name__ == "__main__":
    main()
