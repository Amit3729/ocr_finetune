"""Make synthetic printed Nepali word images that look like phone photos of documents.

Usage: .venv/bin/python scripts/make_printed.py [--train 20000 --val 1000 --test 2000] [--sheet]

Why: training only on handwriting makes the model forget printed text. The plan keeps at
least 30% printed examples in the training mix and always reports printed CER separately.

Text: Nepali words from Tesseract's word list (external/tesseract_langdata_nep, Apache 2.0),
short phrases, numbers and dates (Devanagari and ASCII digits), and English form words.
Words are split by a stable hash, so val/test words never appear in train.
Fonts: Devanagari fonts on this Mac + fonts/google (SIL OFL). A font is used for a text only
if it has a real glyph for every character.
Look: paper and ink colours, then random rotation, perspective, blur, low resolution, noise,
low contrast, shadow and JPEG artefacts.

Output: rec_data/printed/<split>/*.jpg and rec_data/printed_<split>.txt
(path relative to rec_data<TAB>text, the same format as make_label_files.py),
plus rec_data/printed/meta_<split>.tsv (image, font, kind) and rec_data/printed/report.md.
"""
import os
import sys

# Pillow finds Homebrew's fribidi (needed for correct Devanagari shaping) only if this is set
# when the process starts, so restart once with it.
if "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
    env = dict(os.environ, DYLD_FALLBACK_LIBRARY_PATH="/opt/homebrew/lib")
    os.execve(sys.executable, [sys.executable, *sys.argv], env)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import random  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, features  # noqa: E402

from textnorm import ROOT, clean, load_dict  # noqa: E402

LANGDATA = ROOT / "external" / "tesseract_langdata_nep"
SYSTEM_FONTS = [  # (file, face indexes); Marathi faces, Gurmukhi and Tibetan fonts left out
    ("/System/Library/Fonts/Kohinoor.ttc", range(5)),
    ("/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc", range(2)),
    ("/System/Library/Fonts/Supplemental/DevanagariMT.ttc", range(2)),
    ("/System/Library/Fonts/Supplemental/ITFDevanagari.ttc", range(5)),
    ("/System/Library/Fonts/Supplemental/Shree714.ttc", range(4)),
]
ENGLISH = ("Date Page Name Full Name Citizenship Certificate District Ward No. Address Sex Male "
           "Female Father Mother Signature Year Month Day Issue Place Birth Permanent Total Area "
           "Plot No. Owner Remarks Office Nepal Government Form").split()
DIGITS_DEV = str.maketrans("0123456789", "०१२३४५६७८९")


def split_of(text: str) -> str:
    h = int(hashlib.md5(text.encode()).hexdigest(), 16) % 100
    return "test" if h < 5 else "val" if h < 10 else "train"


class TextSampler:
    def __init__(self, split: str, chars: set[str], rng: random.Random):
        words = [clean(w) for w in (LANGDATA / "nep.wordlist").read_text(encoding="utf-8").split("\n")]
        words = [w for w in words if w and all("ऀ" <= c <= "ॿ" for c in w)
                 and all(c in chars for c in w)]
        self.words = [w for w in words if split_of(w) == split]
        self.common = self.words[: max(1, len(self.words) // 10)]  # list is most-frequent first
        self.split, self.rng = split, rng

    def number(self) -> str:
        r = self.rng
        kind = r.choice(["int", "dec", "date", "no", "range", "phone"])
        if kind == "int":
            s = str(r.randint(0, 10 ** r.randint(1, 5)))
        elif kind == "dec":
            s = f"{r.randint(0, 999)}.{r.randint(0, 99):02d}"
        elif kind == "date":
            sep = r.choice("/-.")
            s = f"{r.randint(2040, 2083)}{sep}{r.randint(1, 12):02d}{sep}{r.randint(1, 32):02d}"
        elif kind == "no":
            s = f"{r.choice(['नं.', 'नं', 'कि.नं.', 'वडा नं.', 'No.'])} {r.randint(1, 9999)}"
        elif kind == "range":
            s = f"{r.randint(1, 999)}/{r.randint(1, 99)}"
        else:
            s = f"98{r.randint(0, 99_999_999):08d}"
        return s.translate(DIGITS_DEV) if r.random() < 0.7 else s

    def sample(self) -> tuple[str, str]:
        r = self.rng
        x = r.random()
        if x < 0.62:
            pool = self.common if r.random() < 0.4 else self.words
            return r.choice(pool), "word"
        if x < 0.77:
            return " ".join(r.choice(self.words) for _ in range(r.randint(2, 3))), "phrase"
        if x < 0.92:
            return self.number(), "number"
        word = r.choice(ENGLISH)
        if r.random() < 0.3:
            word += r.choice([":", " :", "."])
        return word, "english"


def load_fonts() -> list[tuple[str, str, int]]:
    out = [(p, f"{Path(p).stem}#{i}", i) for p, idxs in SYSTEM_FONTS if Path(p).exists() for i in idxs]
    out += [(str(p), p.stem, 0) for p in sorted((ROOT / "fonts" / "google").glob("*.ttf"))]
    return out


def looks_same(font, a: str, b: str) -> bool:
    """True when two characters are drawn with (nearly) the same shape in this font."""
    def ink(c):
        m = font.getmask(c)
        arr = np.array(m, dtype=np.uint8).reshape(m.size[1], m.size[0]) if m.size[0] and m.size[1] else None
        return None if arr is None else cv2.resize((arr > 127).astype(np.float32), (32, 32))
    x, y = ink(a), ink(b)
    if x is None or y is None:
        return False
    inter, union = np.minimum(x, y).sum(), np.maximum(x, y).sum()
    return union > 0 and inter / union > 0.8


class Fonts:
    """Fonts with the set of characters each one really draws (not the 'missing glyph' box)."""

    def __init__(self, chars: set[str]):
        self.items, self.cache = [], {}
        for path, name, index in load_fonts():
            try:
                f = ImageFont.truetype(path, 40, index=index, layout_engine=ImageFont.Layout.RAQM)
                missing = bytes(f.getmask(""))  # private-use codepoint: no font has it
                ok = {c for c in chars if c != " " and bytes(f.getmask(c)) not in (missing, b"")}
                # Some fonts (e.g. Hind) draw Devanagari digits with ASCII shapes: the image
                # would show 984 while the label says ९८४. Never use such a font for those digits.
                if any(looks_same(f, a, d) for a, d in zip("0123456789", "०१२३४५६७८९")):
                    ok -= set("०१२३४५६७८९")
            except OSError:
                print(f"skipping unreadable font {name}", file=sys.stderr)
                continue
            if sum("ऀ" <= c <= "ॿ" for c in ok) >= 70:
                self.items.append((path, name, index, ok | {" "}))

    def pick(self, text: str, rng: random.Random):
        usable = [it for it in self.items if all(c in it[3] for c in text)]
        if not usable:
            return None
        path, name, index, _ = rng.choice(usable)
        size = rng.randint(22, 60)
        key = (path, index, size)
        if key not in self.cache:
            self.cache[key] = ImageFont.truetype(path, size, index=index,
                                                 layout_engine=ImageFont.Layout.RAQM)
        return self.cache[key], name


def render(text: str, font, rng: random.Random) -> np.ndarray:
    r = rng
    left, top, right, bottom = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=font)
    px, py = r.randint(2, 14), r.randint(2, 12)
    w, h = right - left + 2 * px, bottom - top + 2 * py
    tint = np.array([r.randint(-12, 6) for _ in range(3)])
    paper = tuple(int(v) for v in np.clip(r.randint(215, 255) + tint, 0, 255))
    ink = r.choice([(r.randint(0, 60),) * 3, (r.randint(10, 40), r.randint(20, 50), r.randint(90, 150)),
                    (r.randint(60, 110),) * 3])
    img = Image.new("RGB", (w, h), paper)
    ImageDraw.Draw(img).text((px - left, py - top), text, font=font, fill=ink,
                             stroke_width=1 if r.random() < 0.1 else 0, stroke_fill=ink)
    a = np.asarray(img).astype(np.float32)

    if r.random() < 0.15:  # thinner or thicker strokes
        k = np.ones((2, 2), np.uint8)
        a = (cv2.dilate if r.random() < 0.5 else cv2.erode)(a, k)
    if r.random() < 0.5:  # slight rotation
        m = cv2.getRotationMatrix2D((w / 2, h / 2), r.uniform(-3, 3), 1.0)
        a = cv2.warpAffine(a, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if r.random() < 0.3:  # slight perspective
        d = 0.04
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + np.float32([[r.uniform(-d, d) * w, r.uniform(-d, d) * h] for _ in range(4)])
        a = cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (w, h),
                                borderMode=cv2.BORDER_REPLICATE)
    if r.random() < 0.3:  # uneven light / shadow
        g = np.linspace(r.uniform(0.6, 1.0), r.uniform(0.9, 1.1), w if r.random() < 0.5 else h)
        a = a * (g[None, :, None] if len(g) == w else g[:, None, None])
    if r.random() < 0.3:  # low contrast
        c = r.uniform(0.5, 0.85)
        a = a * c + (1 - c) * a.mean()
    if r.random() < 0.4:  # low resolution
        f = r.uniform(0.35, 0.8)
        small = cv2.resize(a, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
        a = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if r.random() < 0.5:  # focus blur
        a = cv2.GaussianBlur(a, (0, 0), r.uniform(0.3, 1.2))
    if r.random() < 0.12:  # motion blur
        n = r.randint(3, 5)
        k = np.zeros((n, n), np.float32)
        k[n // 2, :] = 1 / n
        a = cv2.filter2D(a, -1, k)
    if r.random() < 0.5:  # sensor noise
        a = a + np.random.default_rng(r.randint(0, 2**31)).normal(0, r.uniform(2, 12), a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--val", type=int, default=1000)
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--sheet", action="store_true", help="also save a preview sheet of 40 images")
    args = ap.parse_args()
    if not features.check("raqm"):
        raise SystemExit("Pillow cannot shape Devanagari (libraqm/fribidi not found): brew install libraqm")

    chars = load_dict()
    fonts = Fonts(chars)
    print(f"{len(fonts.items)} font faces usable", flush=True)
    out = ROOT / "rec_data" / "printed"
    report = ["# Printed (synthetic) examples", "", f"- font faces: {len(fonts.items)}: "
              + ", ".join(n for _, n, _, _ in fonts.items)]
    preview = []
    for split, count in (("train", args.train), ("val", args.val), ("test", args.test)):
        rng = random.Random({"train": 1, "val": 2, "test": 3}[split])
        sampler = TextSampler(split, chars, rng)
        (out / split).mkdir(parents=True, exist_ok=True)
        labels, meta, kinds, used = [], [], Counter(), Counter()
        n = 0
        while n < count:
            text, kind = sampler.sample()
            text = clean(text)
            if not text or any(c not in chars for c in text):
                continue
            picked = fonts.pick(text, rng)
            if picked is None:
                continue
            font, fname = picked
            img = render(text, font, rng)
            name = f"{split}_{n:06d}.jpg"
            cv2.imwrite(str(out / split / name), img[:, :, ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 95)])
            labels.append(f"printed/{split}/{name}\t{text}\n")
            meta.append(f"{name}\t{fname}\t{kind}\n")
            kinds[kind] += 1
            used[fname] += 1
            if split == "test" and len(preview) < 40:
                preview.append((img, text))
            n += 1
            if n % 2000 == 0:
                print(f"{split}: {n}/{count}", flush=True)
        (ROOT / "rec_data" / f"printed_{split}.txt").write_text("".join(labels))
        (out / f"meta_{split}.tsv").write_text("".join(meta))
        report += ["", f"## {split}", f"- images: {count}, distinct words in pool: {len(sampler.words)}",
                   "- kinds: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common())]
        print(f"{split}: done, {dict(kinds)}", flush=True)
    (out / "report.md").write_text("\n".join(report) + "\n")
    if args.sheet and preview:
        rows = [Image.fromarray(im).resize((max(1, im.shape[1] * 48 // im.shape[0]), 48)) for im, _ in preview]
        sheet = Image.new("RGB", (max(r.width for r in rows), 52 * len(rows)), "white")
        for i, r in enumerate(rows):
            sheet.paste(r, (0, i * 52))
        sheet.save(out / "preview_test.png")
        (out / "preview_test.txt").write_text("".join(f"{i}\t{t}\n" for i, (_, t) in enumerate(preview)))


if __name__ == "__main__":
    main()
