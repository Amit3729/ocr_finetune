"""Crop word boxes from Pascal-VOC XML annotations into individual images.

Usage: .venv/bin/python scripts/crop_words.py
Output: rec_data/<split>/crops/<page>_<idx>.png and rec_data/<split>/crops.tsv
"""
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
PAD = 4  # pixels of context around each box
IMG_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def find_image(xml_path: Path) -> Path | None:
    for ext in IMG_EXTS:
        p = xml_path.with_suffix(ext)
        if p.exists():
            return p
    return None


def main() -> None:
    for split in ("train", "test"):
        src = ROOT / split
        out = ROOT / "rec_data" / split / "crops"
        out.mkdir(parents=True, exist_ok=True)
        rows, size_mismatch, skipped = [], 0, 0
        for xml_path in sorted(src.glob("*.xml"), key=lambda p: p.stem):
            img_path = find_image(xml_path)
            if img_path is None:
                print(f"no image for {xml_path.name}", file=sys.stderr)
                continue
            root = ET.parse(xml_path).getroot()
            img = Image.open(img_path).convert("RGB")
            w = int(root.findtext("size/width") or 0)
            h = int(root.findtext("size/height") or 0)
            if (w, h) != img.size:
                # Phone photos with an EXIF rotation tag: the annotator saw the rotated view.
                rotated = ImageOps.exif_transpose(img)
                if rotated.size == (w, h):
                    img = rotated
                else:
                    size_mismatch += 1
            for i, obj in enumerate(root.iter("object")):
                if obj.findtext("name") != "text":
                    skipped += 1
                    continue
                bb = obj.find("bndbox")
                x0, y0, x1, y1 = (int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))
                x0, y0 = max(0, x0 - PAD), max(0, y0 - PAD)
                x1, y1 = min(img.width, x1 + PAD), min(img.height, y1 + PAD)
                if x1 - x0 < 4 or y1 - y0 < 4:
                    skipped += 1
                    continue
                name = f"{xml_path.stem}_{i:03d}.png"
                img.crop((x0, y0, x1, y1)).save(out / name)
                rows.append((f"crops/{name}", xml_path.stem, x0, y0, x1, y1))
        with open(ROOT / "rec_data" / split / "crops.tsv", "w", newline="") as f:
            wr = csv.writer(f, delimiter="\t")
            wr.writerow(("crop", "page", "x0", "y0", "x1", "y1"))
            wr.writerows(rows)
        print(f"{split}: {len(rows)} crops, {skipped} skipped, {size_mismatch} pages with size mismatch")


if __name__ == "__main__":
    main()
