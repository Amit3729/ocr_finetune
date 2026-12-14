"""Score a recognizer on corrected labels: CER, WER, exact match, ms per word.

Usage:
  .venv/bin/python scripts/eval_rec.py --name baseline                       # stock model, test labels
  .venv/bin/python scripts/eval_rec.py --name ft1 --model-dir export/ft1     # fine-tuned model
  .venv/bin/python scripts/eval_rec.py --name ft1-printed --label-file F --data-dir D --kind printed

Predictions and labels both go through textnorm.clean() before comparing.
Model settings match the services: CPU, 4 threads, MKL-DNN off.
Results go to results/<name>.json and one row is appended to results/results.md.

Seen/unseen split: a test word is "seen" if its text also appears in the training labels
(different images of the same word), "unseen" otherwise. After fine-tuning, a much lower CER on
seen than unseen words means the model memorised spellings instead of learning to read.
Compare runs only when they used the same --train-files (recorded in the JSON as seen_split).
"""
import argparse
import json
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from textnorm import ROOT, clean


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def page_kind(split: str) -> dict[str, str]:
    """page id -> 'font' for the not_handwriting folder (handwriting-style fonts), else 'handwritten'."""
    out = {}
    pages_dir = split.removeprefix("lines_")  # lines_test crops come from test/ pages
    for x in (ROOT / pages_dir).glob("*.xml"):
        folder = ET.parse(x).getroot().findtext("folder") or ""
        out[x.stem] = "font" if folder == "not_handwriting" else "handwritten"
    return out


def load_split_labels(split: str) -> list[dict]:
    """labels.tsv rows with status ok, last line per crop wins, in labelling order."""
    rows: dict[str, dict] = {}
    kinds = page_kind(split)
    for line in (ROOT / "rec_data" / split / "labels.tsv").read_text().splitlines():
        parts = line.split("\t")
        if len(parts) != 4:
            continue
        crop, text, status, source = parts
        rows.pop(crop, None)
        if status == "ok" and text:
            page = Path(crop).stem.rsplit("_", 1)[0]
            rows[crop] = {"path": ROOT / "rec_data" / split / crop, "label": text,
                          "source": source, "kind": kinds.get(page, "handwritten")}
    return list(rows.values())


def load_label_file(label_file: Path, data_dir: Path, kind: str) -> list[dict]:
    out = []
    for line in label_file.read_text().splitlines():
        if "\t" in line:
            path, text = line.split("\t", 1)
            out.append({"path": data_dir / path, "label": clean(text), "source": "file", "kind": kind})
    return out


def training_words(files: list[Path] | None) -> tuple[set[str], list[str]]:
    """Words the model trained on, for the seen/unseen split.

    Default: rec_data/train.txt (handwriting) + rec_data/printed_train.txt. Before train.txt
    exists, the checked train labels (rec_data/train/labels.tsv) stand in for it.
    """
    used, words = [], set()
    if files is None:
        hand = ROOT / "rec_data" / "train.txt"
        files = [hand if hand.exists() else ROOT / "rec_data" / "train" / "labels.tsv",
                 ROOT / "rec_data" / "printed_train.txt"]
    for f in files:
        if not f.exists():
            continue
        used.append(str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f))
        for line in f.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) < 2 or (len(parts) == 4 and parts[2] != "ok"):
                continue  # labels.tsv rows: only status=ok
            words.update(clean(parts[1]).split())
    return words, used


def score(rows: list[dict]) -> dict:
    ce = sum(r["char_err"] for r in rows)
    cl = sum(len(r["label"]) for r in rows)
    we = sum(r["word_err"] for r in rows)
    wl = sum(len(r["label"].split()) for r in rows)
    return {"n": len(rows), "cer": round(ce / max(cl, 1), 4), "wer": round(we / max(wl, 1), 4),
            "exact": round(sum(r["pred"] == r["label"] for r in rows) / max(len(rows), 1), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model-dir", help="exported inference model; default is the stock model")
    ap.add_argument("--split", default="test")
    ap.add_argument("--label-file", type=Path)
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--kind", default="printed")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--train-files", type=Path, nargs="+",
                    help="label files the model trained on, for the seen/unseen word split "
                         "(default: rec_data/train.txt + rec_data/printed_train.txt)")
    args = ap.parse_args()

    if args.label_file:
        rows = load_label_file(args.label_file, args.data_dir or args.label_file.parent, args.kind)
    else:
        rows = load_split_labels(args.split)
    if not rows:
        raise SystemExit("no labelled words to score")

    from paddleocr import TextRecognition

    kw = {"model_dir": args.model_dir} if args.model_dir else {}
    model = TextRecognition(model_name="devanagari_PP-OCRv5_mobile_rec", device="cpu",
                            enable_mkldnn=False, cpu_threads=4, **kw)
    model.predict([str(rows[0]["path"])])  # warm-up, not timed
    t0 = time.perf_counter()
    preds = model.predict([str(r["path"]) for r in rows], batch_size=args.batch_size)
    ms = (time.perf_counter() - t0) * 1000 / len(rows)

    for r, p in zip(rows, preds):
        r["pred"] = clean(p["rec_text"])
        r["conf"] = float(p["rec_score"])
        r["char_err"] = edit_distance(r["pred"], r["label"])
        r["word_err"] = edit_distance(r["pred"].split(), r["label"].split())

    # seen = every word of the label also appears in the training labels (other images of
    # the same text). A fine-tuned model that memorised spellings scores much better on seen.
    train_words, train_files = training_words(args.train_files)
    groups = defaultdict(list)
    for r in rows:
        groups[f"kind={r['kind']}"].append(r)
        groups[f"source={r['source']}"].append(r)
        if r["source"] in ("accepted", "edited"):
            groups["source=draft-assisted"].append(r)
        seen = all(w in train_words for w in r["label"].split())
        groups[f"words={'seen' if seen else 'unseen'}-in-train"].append(r)
    result = {
        "name": args.name, "model_dir": args.model_dir or "stock", "ms_per_word": round(ms, 1),
        "batch_size": args.batch_size,
        "seen_split": {"train_files": train_files, "distinct_train_words": len(train_words)},
        "all": score(rows),
        "groups": {k: score(v) for k, v in sorted(groups.items())},
        # CER on growing shares of the labels, in labelling order: stable means enough labels
        "stability": {f"{p}%": score(rows[: max(1, len(rows) * p // 100)])["cer"] for p in (25, 50, 75, 100)},
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    errors = sorted(rows, key=lambda r: -r["char_err"])[:50]
    (out / f"{args.name}_worst.tsv").write_text("".join(
        f"{Path(r['path']).name}\t{r['label']}\t{r['pred']}\t{r['conf']:.2f}\n" for r in errors))

    g = result["groups"]
    def cell(key, metric):
        return f"{g[key][metric]:.3f} (n={g[key]['n']})" if key in g else ""
    md = out / "results.md"
    header = ("| Run | Data | Model | Handwritten CER | Handwritten WER | Blind-label CER | "
              "Draft-assisted CER | Font-page CER | Printed CER | ms/crop | "
              "Seen-word CER | Unseen-word CER |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    if not md.exists():
        md.write_text(header)
    elif "Seen-word CER" not in md.read_text().splitlines()[0]:
        # older table without the seen/unseen columns: new header, empty cells on old rows
        old = md.read_text().splitlines()[2:]
        md.write_text(header + "".join(f"{l}  |  |\n" for l in old if l.strip()))
    data = args.label_file.name if args.label_file else args.split  # test = word crops, lines_test = line crops
    with open(md, "a") as f:
        f.write(f"| {args.name} | {data} | {result['model_dir']} | {cell('kind=handwritten', 'cer')} | "
                f"{cell('kind=handwritten', 'wer')} | {cell('source=blind', 'cer')} | "
                f"{cell('source=draft-assisted', 'cer')} | {cell('kind=font', 'cer')} | "
                f"{cell('kind=printed', 'cer')} | {ms:.0f} | "
                f"{cell('words=seen-in-train', 'cer')} | {cell('words=unseen-in-train', 'cer')} |\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
