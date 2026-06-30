import base64
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


NOTEBOOKS = [
    Path("/Users/adityasriram/Documents/AIM3/editforgithub_scgpt_finetuning.ipynb"),
    Path("/Users/adityasriram/Downloads/editforgithub_scgpt_finetuning.ipynb"),
    Path("/Users/adityasriram/Documents/AIM3/editforgithub_scgpt_finetuning.pre_cleanup_backup.ipynb"),
    Path("/Users/adityasriram/Documents/AIM3/editforgithub_scgpt_finetuning.pre_fig3b_backup.ipynb"),
    Path("/Users/adityasriram/Documents/AIM3/editforgithub_scgpt_finetuning.pre_shap_interactions_backup.ipynb"),
    Path("/Users/adityasriram/Documents/AIM3/editforgithub_scgpt_finetuning.pre_upset_backup.ipynb"),
]

OUT_DIR = Path("scgpt_expression_change_boxplot_examples")
IMG_DIR = OUT_DIR / "extracted_notebook_images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def get_text_preview(cell):
    source = "".join(cell.get("source") or [])
    return " ".join(source.split())[:120]


items = []
for nb_path in NOTEBOOKS:
    if not nb_path.exists():
        continue
    nb = json.loads(nb_path.read_text())
    for cell_i, cell in enumerate(nb.get("cells", [])):
        preview = get_text_preview(cell)
        for out_i, output in enumerate(cell.get("outputs", []) or []):
            data = output.get("data") or {}
            image_data = data.get("image/png")
            if not image_data:
                continue
            if isinstance(image_data, list):
                image_data = "".join(image_data)
            out_path = IMG_DIR / f"{nb_path.stem}_cell{cell_i:03d}_out{out_i:02d}.png"
            out_path.write_bytes(base64.b64decode(image_data))
            items.append((out_path, nb_path.name, cell_i, out_i, preview))

thumb_w, thumb_h = 360, 230
label_h = 72
cols = 3
rows = max(1, (len(items) + cols - 1) // cols)
sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + label_h)), "white")
draw = ImageDraw.Draw(sheet)
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 12)
except Exception:
    font = ImageFont.load_default()

manifest_lines = []
for idx, (path, nb_name, cell_i, out_i, preview) in enumerate(items):
    img = Image.open(path).convert("RGB")
    img.thumbnail((thumb_w - 14, thumb_h - 14), Image.Resampling.LANCZOS)
    x = (idx % cols) * thumb_w
    y = (idx // cols) * (thumb_h + label_h)
    sheet.paste(img, (x + (thumb_w - img.width) // 2, y + 7))
    label = f"{idx}: {nb_name}\ncell {cell_i}, output {out_i}\n{preview[:80]}"
    draw.text((x + 8, y + thumb_h + 4), label, fill=(20, 20, 20), font=font)
    manifest_lines.append(f"{idx}\t{path}\t{nb_name}\tcell={cell_i}\tout={out_i}\t{preview}")

sheet_path = OUT_DIR / "notebook_image_contact_sheet.png"
sheet.save(sheet_path, dpi=(180, 180))
(OUT_DIR / "notebook_image_manifest.tsv").write_text("\n".join(manifest_lines) + "\n")
print(f"extracted {len(items)} images")
print(sheet_path.resolve())
