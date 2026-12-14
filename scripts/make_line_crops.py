"""Make a line-crop test set the way the document OCR service sees it, and measure detector recall.

Usage: .venv/bin/python scripts/make_line_crops.py [--split test] [--max-side 1600] [--limit N]

Copies rc_chatbot/ocr_test/run_ocr_doc.py (read, not changed):
  exif_transpose -> resize (long side <= max_side, x2 if under 1000 px) -> BGR array ->
  PaddleOCR(PP-OCRv5_server_det + devanagari_PP-OCRv5_mobile_rec, no orientation/unwarping/
  text-line models, text_rec_score_thresh=0, CPU, 4 threads, MKL-DNN off), pipeline detector
  defaults (limit_side_len=64, limit_type=min, max 4000). Rotation is fixed at 0: these pages
  are upright, while the service's rotate=auto could pick a wrong direction on handwriting.
Lines are cut with the pipeline's own CropByPolys(quad), so crops match what the recognizer gets.

Output, in rec_data/lines_<split>/:
  crops/<page>_L<nnn>.png   one detected line each
  crops.tsv                 crop, page, polygon
  prelabels.tsv             the service's reading of each line (draft for label_tool.py)
  pages.tsv                 per page: seconds, lines, word boxes, recall, unmatched lines
  report.md                 totals

Detector recall: a hand-drawn word box counts as found when >= 50% of its area is inside some
detected line. A detected line is "unmatched" when < 30% of it overlaps any word box (noise,
ruled lines, or text the annotators skipped).
Pages run in a fixed random order and the script resumes, so any finished part is a fair sample.
"""
import argparse
import csv
import json
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
UPSCALE_BELOW, SCALE = 1000, 2.0  # run_ocr_doc.py defaults
IMG_EXTS = (".jpg", ".jpeg", ".png")


def resize(image: Image.Image, max_side: int) -> tuple[Image.Image, float]:
    """run_ocr_doc._resize, also returning the factor."""
    long_side = max(image.size)
    factor = SCALE if long_side < UPSCALE_BELOW else 1.0
    if long_side * factor > max_side:
        factor = max_side / long_side
    if factor != 1:
        image = image.resize((round(image.width * factor), round(image.height * factor)),
                             Image.Resampling.LANCZOS)
    return image, factor


def word_boxes(xml_path: Path) -> tuple[list[tuple[int, int, int, int]], tuple[int, int]]:
    root = ET.parse(xml_path).getroot()
    size = (int(root.findtext("size/width")), int(root.findtext("size/height")))
    boxes = []
    for obj in root.iter("object"):
        if obj.findtext("name") == "text":
            bb = obj.find("bndbox")
            boxes.append(tuple(int(float(bb.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax")))
    return boxes, size


def overlap_stats(polys, boxes, shape) -> tuple[int, int]:
    """(word boxes found, detected lines unmatched), via rasterised masks."""
    h, w = shape
    line_mask = np.zeros((h, w), np.uint8)
    for p in polys:
        cv2.fillPoly(line_mask, [np.round(p).astype(np.int32)], 1)
    word_mask = np.zeros((h, w), np.uint8)
    found = 0
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        word_mask[y0:y1, x0:x1] = 1
        found += line_mask[y0:y1, x0:x1].mean() >= 0.5
    unmatched = 0
    for p in polys:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        area = m.sum()
        unmatched += area == 0 or (m & word_mask).sum() / area < 0.3
    return int(found), int(unmatched)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-side", type=int, default=1600, help="doc API default 1600; citizenship uses 1200")
    ap.add_argument("--limit", type=int, help="stop after this many new pages")
    args = ap.parse_args()

    out = ROOT / "rec_data" / f"lines_{args.split}"
    (out / "crops").mkdir(parents=True, exist_ok=True)
    pages_tsv = out / "pages.tsv"
    done = set()
    if pages_tsv.exists():
        with open(pages_tsv) as f:
            done = {r["page"] for r in csv.DictReader(f, delimiter="\t")}
    else:
        pages_tsv.write_text("page\tseconds\tused_size\tlines\twords\twords_found\tlines_unmatched\tframe_ok\n")
    if not (out / "crops.tsv").exists():
        (out / "crops.tsv").write_text("crop\tpage\tpolygon\n")

    xmls = sorted((ROOT / args.split).glob("*.xml"), key=lambda p: (len(p.stem), p.stem))
    random.Random(0).shuffle(xmls)
    todo = [x for x in xmls if x.stem not in done][: args.limit]
    print(f"{len(done)} pages done, {len(todo)} to go", flush=True)

    from paddleocr import PaddleOCR
    from paddlex.inference.pipelines.components import CropByPolys

    model = PaddleOCR(
        text_detection_model_name="PP-OCRv5_server_det",
        text_recognition_model_name="devanagari_PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
        text_rec_score_thresh=0.0, device="cpu", cpu_threads=4, enable_mkldnn=False,
    )
    crop_by_polys = CropByPolys(det_box_type="quad")

    for n, xml_path in enumerate(todo, 1):
        img_path = next(xml_path.with_suffix(e) for e in IMG_EXTS if xml_path.with_suffix(e).exists())
        with Image.open(img_path) as opened:
            original = ImageOps.exif_transpose(opened).convert("RGB")  # as the service does
        boxes, xml_size = word_boxes(xml_path)
        frame_ok = original.size == xml_size  # word boxes are in this frame
        image, factor = resize(original, args.max_side)
        bgr = np.asarray(image)[:, :, ::-1].copy()

        t0 = time.perf_counter()
        res = list(model.predict(input=bgr))[0]
        seconds = time.perf_counter() - t0
        polys = [np.asarray(p, dtype=np.float32) for p in res["dt_polys"]]
        texts, scores = res["rec_texts"], res["rec_scores"]
        if len(texts) != len(polys):
            raise SystemExit(f"{xml_path.stem}: {len(polys)} boxes but {len(texts)} texts")
        crops = list(crop_by_polys(bgr, polys)) if polys else []

        rows, drafts = [], []
        for i, (crop, poly, text, score) in enumerate(zip(crops, polys, texts, scores)):
            name = f"{xml_path.stem}_L{i:03d}.png"
            cv2.imwrite(str(out / "crops" / name), crop)
            rows.append(f"crops/{name}\t{xml_path.stem}\t{json.dumps(np.round(poly, 1).tolist())}\n")
            text = text.replace("\t", " ").replace("\n", " ")
            drafts.append(f"crops/{name}\t{text}\t{float(score):.3f}\n")

        if frame_ok:
            scaled = [tuple(round(v * factor) for v in b) for b in boxes]
            found, unmatched = overlap_stats(polys, scaled, bgr.shape[:2])
        else:
            found, unmatched = "", ""
        with open(out / "crops.tsv", "a") as f:
            f.writelines(rows)
        with open(out / "prelabels.tsv", "a") as f:
            f.writelines(drafts)
        with open(pages_tsv, "a") as f:  # written last: marks the page done
            f.write(f"{xml_path.stem}\t{seconds:.1f}\t{image.width}x{image.height}\t{len(polys)}\t"
                    f"{len(boxes)}\t{found}\t{unmatched}\t{int(frame_ok)}\n")
        print(f"[{n}/{len(todo)}] {xml_path.stem}: {len(polys)} lines, {seconds:.1f}s, "
              f"words found {found}/{len(boxes)}", flush=True)

    write_report(out)


def write_report(out: Path) -> None:
    with open(out / "pages.tsv") as f:
        pages = list(csv.DictReader(f, delimiter="\t"))
    ok = [p for p in pages if p["frame_ok"] == "1"]
    words = sum(int(p["words"]) for p in ok)
    found = sum(int(p["words_found"]) for p in ok)
    lines = sum(int(p["lines"]) for p in pages)
    unmatched = sum(int(p["lines_unmatched"]) for p in ok)
    lines_ok = sum(int(p["lines"]) for p in ok)
    secs = sorted(float(p["seconds"]) for p in pages)
    worst = sorted(ok, key=lambda p: int(p["words_found"]) / max(int(p["words"]), 1))[:10]
    report = [
        "# Line crops: detector on handwritten pages", "",
        f"- pages: {len(pages)} ({len(pages) - len(ok)} skipped for recall: EXIF view differs from the boxes)",
        f"- detected lines (crops): {lines}",
        f"- detector recall, hand-drawn word boxes >= 50% inside a line: {found}/{words} = {found / max(words, 1):.1%}",
        f"- detected lines with < 30% overlap with any word box: {unmatched}/{lines_ok} = {unmatched / max(lines_ok, 1):.1%}",
        f"- seconds per page (pipeline, this CPU, other jobs may be running): median {secs[len(secs) // 2]:.1f}, max {secs[-1]:.1f}",
        "", "Lowest recall pages: " + ", ".join(
            f"{p['page']} ({int(p['words_found'])}/{p['words']})" for p in worst), "",
    ]
    (out / "report.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
