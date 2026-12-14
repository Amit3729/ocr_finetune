"""Make numbered contact sheets of word crops, in label_tool.py order, for reading by eye.

Usage: .venv/bin/python scripts/make_sheet.py --split train --start 0 --count 100 --out DIR
Writes DIR/sheet_<start>.png (20 words each) and prints "number<TAB>crop" for each word.
Numbers are positions in the label tool's order (0-based), so drafts line up with it.
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from label_tool import Store

PER_SHEET, ROW_H, IMG_H = 20, 84, 74


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    store = Store(args.split, 0)
    end = min(args.start + args.count, len(store.order))
    for s in range(args.start, end, PER_SHEET):
        idxs = range(s, min(s + PER_SHEET, end))
        ims = []
        for i in idxs:
            im = Image.open(store.base / store.order[i]).convert("RGB")
            ims.append(im.resize((max(1, round(im.width * IMG_H / im.height)), IMG_H)))
        width = min(max(im.width for im in ims) + 70, 1400)
        sheet = Image.new("RGB", (width, len(ims) * ROW_H), "white")
        draw = ImageDraw.Draw(sheet)
        for row, (i, im) in enumerate(zip(idxs, ims)):
            draw.text((4, row * ROW_H + 34), str(i), fill="red")
            sheet.paste(im.crop((0, 0, min(im.width, width - 60), IMG_H)), (60, row * ROW_H + 5))
            print(f"{i}\t{store.order[i]}")
        sheet.save(args.out / f"sheet_{s:05d}.png")


if __name__ == "__main__":
    main()
