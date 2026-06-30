from pathlib import Path
import re
import xml.etree.ElementTree as ET


SOURCE = Path(
    "/Users/adityasriram/Library/CloudStorage/OneDrive-UniversityofPittsburgh/"
    "Park, HJ's files - C2S_GenAISHAP/figs/Fig4_manuscriptfinal.svg"
)

WORKSPACE_OUT = Path("Fig4_manuscriptfinal_SHAP_fonts_larger.svg")

NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)
NS_TAG = f"{{{NS}}}"

TOKEN_RE = re.compile(
    r"[AaCcHhLlMmQqSsTtVvZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
)


def path_bbox(d):
    toks = TOKEN_RE.findall(d or "")
    i = 0
    cmd = None
    x = y = 0.0
    sx = sy = 0.0
    pts = []

    def iscmd(t):
        return len(t) == 1 and t.isalpha()

    def num():
        nonlocal i
        value = float(toks[i])
        i += 1
        return value

    def hasnum():
        return i < len(toks) and not iscmd(toks[i])

    while i < len(toks):
        if iscmd(toks[i]):
            cmd = toks[i]
            i += 1
        if cmd is None:
            break

        rel = cmd.islower()
        c = cmd.upper()
        try:
            if c == "M":
                first = True
                while hasnum():
                    nx, ny = num(), num()
                    if rel:
                        nx += x
                        ny += y
                    x, y = nx, ny
                    pts.append((x, y))
                    if first:
                        sx, sy = x, y
                        first = False
                    cmd = "l" if rel else "L"
            elif c == "L":
                while hasnum():
                    nx, ny = num(), num()
                    if rel:
                        nx += x
                        ny += y
                    x, y = nx, ny
                    pts.append((x, y))
            elif c == "H":
                while hasnum():
                    nx = num()
                    if rel:
                        nx += x
                    x = nx
                    pts.append((x, y))
            elif c == "V":
                while hasnum():
                    ny = num()
                    if rel:
                        ny += y
                    y = ny
                    pts.append((x, y))
            elif c == "C":
                while hasnum():
                    vals = [num() for _ in range(6)]
                    coords = [
                        (vals[0], vals[1]),
                        (vals[2], vals[3]),
                        (vals[4], vals[5]),
                    ]
                    if rel:
                        coords = [(a + x, b + y) for a, b in coords]
                    pts.extend(coords)
                    x, y = coords[-1]
            elif c in ("S", "Q"):
                while hasnum():
                    vals = [num() for _ in range(4)]
                    coords = [(vals[0], vals[1]), (vals[2], vals[3])]
                    if rel:
                        coords = [(a + x, b + y) for a, b in coords]
                    pts.extend(coords)
                    x, y = coords[-1]
            elif c == "T":
                while hasnum():
                    nx, ny = num(), num()
                    if rel:
                        nx += x
                        ny += y
                    x, y = nx, ny
                    pts.append((x, y))
            elif c == "A":
                while hasnum():
                    vals = [num() for _ in range(7)]
                    nx, ny = vals[5], vals[6]
                    if rel:
                        nx += x
                        ny += y
                    x, y = nx, ny
                    pts.append((x, y))
            elif c == "Z":
                x, y = sx, sy
                pts.append((x, y))
            else:
                break
        except Exception:
            break

    if not pts:
        return None
    xs = [a for a, _ in pts]
    ys = [b for _, b in pts]
    return min(xs), min(ys), max(xs), max(ys)


def combine_bboxes(bboxes):
    bboxes = [b for b in bboxes if b is not None]
    if not bboxes:
        return None
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )


def in_any_box(cx, cy, boxes):
    return any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, x1, y0, y1 in boxes)


def prepend_scale_transform(el, bbox, scale, center_bbox=None, anchor="center"):
    if center_bbox is None:
        center_bbox = bbox
    if anchor == "left":
        cx = center_bbox[0]
    else:
        cx = (center_bbox[0] + center_bbox[2]) / 2
    cy = (center_bbox[1] + center_bbox[3]) / 2
    old = el.get("transform", "").strip()
    transform = f"translate({cx:.4f} {cy:.4f}) scale({scale:.4f}) translate({-cx:.4f} {-cy:.4f})"
    if old:
        transform = f"{transform} {old}"
    el.set("transform", transform)


def main():
    tree = ET.parse(SOURCE)
    root = tree.getroot()
    parent = {child: par for par in root.iter() for child in par}

    # Regions are in the SVG viewBox coordinate system. They cover only panel C/D
    # waterfall y-axis labels, bottom axis labels/ticks, and f(x)/E[f(X)] labels.
    axis_label_boxes = [
        # Panel C: four waterfall y-axis label columns
        (0, 160, 318, 475),
        (255, 382, 318, 475),
        (500, 606, 318, 475),
        (730, 836, 318, 475),
        # Panel D: two waterfall y-axis label columns
        (0, 160, 540, 700),
        (255, 382, 540, 700),
    ]
    annotation_boxes = [
        # Panel C f(x) labels
        (216, 256, 300, 310),
        (436, 480, 300, 310),
        (662, 704, 300, 310),
        (842, 884, 300, 310),
        # Panel C E[f(X)] labels
        (160, 250, 489.8, 497),
        (385, 475, 489.8, 497),
        (600, 700, 489.8, 497),
        (820, 920, 489.8, 497),
        # Panel D f(x) labels
        (210, 260, 526, 535),
        (385, 445, 526, 535),
        # Panel D E[f(X)] labels
        (145, 250, 716, 722),
        (385, 475, 716, 722),
    ]

    units = []
    leaf_group_ids = set()

    # Collect leaf glyph groups. Most Illustrator-exported text is one glyph
    # per leaf group; parent groups are intentionally skipped to avoid double-scaling.
    for g in root.iter(NS_TAG + "g"):
        if list(g.findall(".//" + NS_TAG + "g")):
            continue
        b = combine_bboxes([path_bbox(path.get("d")) for path in g.findall(".//" + NS_TAG + "path")])
        if not b:
            continue
        w = b[2] - b[0]
        h = b[3] - b[1]
        if w < 0.05 or h < 1.35:
            continue
        cx = (b[0] + b[2]) / 2
        cy = (b[1] + b[3]) / 2
        gid = g.get("id", "")
        units.append({"element": g, "bbox": b, "cx": cx, "cy": cy, "gid": gid})
        if gid:
            leaf_group_ids.add(gid)

    # Collect direct path glyphs that are not inside a leaf glyph group
    # but are part of compound labels such as E[f(X)].
    for path in root.iter(NS_TAG + "path"):
        b = path_bbox(path.get("d"))
        if not b:
            continue
        w = b[2] - b[0]
        h = b[3] - b[1]
        if w < 0.05 or h < 1.35:
            continue
        # Skip paths inside already-scaled leaf groups.
        par = parent.get(path)
        skip = False
        while par is not None:
            gid = par.get("id")
            if gid in leaf_group_ids:
                skip = True
                break
            par = parent.get(par)
        if skip:
            continue
        cx = (b[0] + b[2]) / 2
        cy = (b[1] + b[3]) / 2
        units.append({"element": path, "bbox": b, "cx": cx, "cy": cy, "gid": path.get("id", "")})

    grouped = []
    for kind, boxes, scale in [
        ("axis", axis_label_boxes, 1.08),
        ("annotation", annotation_boxes, 1.14),
    ]:
        for box_i, box in enumerate(boxes):
            x0, x1, y0, y1 = box
            box_units = [
                u
                for u in units
                if x0 <= u["cx"] <= x1 and y0 <= u["cy"] <= y1
            ]
            line_groups = []
            for u in sorted(box_units, key=lambda item: (item["cy"], item["cx"])):
                placed = False
                for group in line_groups:
                    if abs(group["cy"] - u["cy"]) < 2.0:
                        group["items"].append(u)
                        group["cy"] = sum(item["cy"] for item in group["items"]) / len(group["items"])
                        placed = True
                        break
                if not placed:
                    line_groups.append({"cy": u["cy"], "items": [u]})
            for group in line_groups:
                grouped.append((kind, box_i, scale, group["items"]))

    selected = 0
    for _, _, scale, items in grouped:
        if not items:
            continue
        group_bbox = combine_bboxes([u["bbox"] for u in items])
        for u in items:
            prepend_scale_transform(
                u["element"],
                u["bbox"],
                scale,
                center_bbox=group_bbox,
                anchor="left",
            )
            selected += 1

    tree.write(WORKSPACE_OUT, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {WORKSPACE_OUT.resolve()}")
    print(f"Scaled outlined label elements: {selected}")
    print(f"Scaled label lines: {len(grouped)}")


if __name__ == "__main__":
    main()
