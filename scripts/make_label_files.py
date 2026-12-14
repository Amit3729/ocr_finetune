"""Turn corrected labels into PaddleOCR recognition label files, plus a dataset report.

Usage: .venv/bin/python scripts/make_label_files.py [--val-share 0.1]
Reads rec_data/{train,test}/labels.tsv, writes rec_data/{train,val,test}.txt
(path relative to rec_data/<TAB>text) and rec_data/report.md.

- Only status=ok labels; illegible and empty ones are dropped.
- Validation pages are taken from train/ by whole page (writer unknown, so a page is the
  unit), stratified by source folder and fixed by seed, so no page is in two splits.
- Pages whose image is a byte-identical copy of an earlier page are dropped.
- Labels with characters outside the model's dictionary are left out and listed in the
  report: the model cannot learn them without a custom dictionary (plan Step 0.3).
"""
import argparse
import hashlib
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from textnorm import ROOT, clean, load_dict

IMG_EXTS = (".jpg", ".jpeg", ".png")


def page_meta(split: str) -> dict[str, dict]:
    meta, seen = {}, {}
    for x in sorted((ROOT / split).glob("*.xml"), key=lambda p: (len(p.stem), p.stem)):
        img = next((x.with_suffix(e) for e in IMG_EXTS if x.with_suffix(e).exists()), None)
        digest = hashlib.md5(img.read_bytes()).hexdigest() if img else None
        folder = ET.parse(x).getroot().findtext("folder") or ""
        meta[x.stem] = {"folder": folder, "dup_of": seen.get(digest),
                        "kind": "font" if folder == "not_handwriting" else "handwritten"}
        seen.setdefault(digest, x.stem)
    return meta


def read_labels(split: str) -> dict[str, tuple[str, str]]:
    p = ROOT / "rec_data" / split / "labels.tsv"
    out: dict[str, tuple[str, str]] = {}
    if p.exists():
        for line in p.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) == 4:
                out[parts[0]] = (parts[1], parts[2])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-share", type=float, default=0.1)
    args = ap.parse_args()
    chars = load_dict()
    report = ["# Dataset report", ""]
    outside: Counter = Counter()
    splits: dict[str, list[tuple[str, str, str]]] = defaultdict(list)  # split -> (path, text, page)
    stats: dict[str, Counter] = defaultdict(Counter)

    for split in ("train", "test"):
        meta = page_meta(split)
        if split == "train":  # choose validation pages, stratified by folder
            by_folder = defaultdict(list)
            for page, m in meta.items():
                if not m["dup_of"]:
                    by_folder[m["folder"]].append(page)
            val_pages = set()
            rng = random.Random(0)
            for pages in by_folder.values():
                pages.sort()
                rng.shuffle(pages)
                val_pages.update(pages[: round(len(pages) * args.val_share)])
        for crop, (text, status) in read_labels(split).items():
            page = Path(crop).stem.rsplit("_", 1)[0]
            m = meta.get(page, {"dup_of": None, "kind": "handwritten"})
            target = "val" if split == "train" and page in val_pages else split
            st = stats[target]
            if m["dup_of"]:
                st["dropped: duplicate page"] += 1
                continue
            if status != "ok" or not clean(text):
                st[f"dropped: {status if status != 'ok' else 'empty'}"] += 1
                continue
            text = clean(text)
            missing = {c for c in text if c not in chars}
            if missing:
                outside.update(missing)
                st["dropped: characters outside dictionary"] += 1
                continue
            splits[target].append((f"{split}/{crop}", text, page))
            st[f"kept: {m['kind']}"] += 1

    for name in ("train", "val", "test"):
        rows = splits[name]
        (ROOT / "rec_data" / f"{name}.txt").write_text("".join(f"{p}\t{t}\n" for p, t, _ in rows))
        report += [f"## {name}", "", f"- words: {len(rows)}", f"- pages: {len({pg for *_, pg in rows})}"]
        report += [f"- {k}: {v}" for k, v in sorted(stats[name].items())]
        report.append("")

    used = Counter(c for rows in splits.values() for _, t, _ in rows for c in t)
    report += ["## Character coverage", "",
               f"- distinct characters in kept labels: {len(used)} of {len(chars) - 1} in the dictionary",
               "- outside the dictionary (labels dropped): " + (", ".join(
                   f"{c} U+{ord(c):04X} ×{n}" for c, n in outside.most_common()) or "none"), ""]
    (ROOT / "rec_data" / "report.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
