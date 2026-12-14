"""Draft a label for every word crop with the pretrained recognizer.

Usage: .venv/bin/python scripts/prelabel.py [--model-dir DIR]
Writes rec_data/<split>/prelabels.tsv (crop<TAB>text<TAB>score), appending as it goes,
so it can be stopped and resumed. The test split runs first.
"""
import argparse
import csv
import sys
from pathlib import Path

from paddleocr import TextRecognition

ROOT = Path(__file__).resolve().parent.parent
BATCH = 64


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", help="exported inference model; default is the stock model")
    args = ap.parse_args()
    kw = {"model_dir": args.model_dir} if args.model_dir else {}
    model = TextRecognition(model_name="devanagari_PP-OCRv5_mobile_rec", **kw)

    for split in ("test", "train"):
        base = ROOT / "rec_data" / split
        with open(base / "crops.tsv") as f:
            crops = [r["crop"] for r in csv.DictReader(f, delimiter="\t")]
        out = base / "prelabels.tsv"
        done = set()
        if out.exists():
            with open(out) as f:
                done = {line.split("\t", 1)[0] for line in f}
        todo = [c for c in crops if c not in done]
        print(f"{split}: {len(done)} done, {len(todo)} to go", flush=True)
        with open(out, "a") as f:
            for i in range(0, len(todo), BATCH):
                chunk = todo[i : i + BATCH]
                res = model.predict([str(base / c) for c in chunk], batch_size=BATCH)
                for c, r in zip(chunk, res):
                    text = r["rec_text"].replace("\t", " ").replace("\n", " ")
                    f.write(f"{c}\t{text}\t{float(r['rec_score']):.3f}\n")
                f.flush()
                if (i // BATCH) % 20 == 0:
                    print(f"{split}: {len(done) + i + len(chunk)}/{len(crops)}", flush=True)
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
