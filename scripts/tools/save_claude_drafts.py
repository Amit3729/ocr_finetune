"""Append Claude's readings to rec_data/<split>/claude_drafts.tsv.

Usage: .venv/bin/python scripts/tools/save_claude_drafts.py INDEX_TSV READINGS_TSV [--split train]
INDEX_TSV: "number<TAB>crop" from make_sheet.py. READINGS_TSV: "number<TAB>text<TAB>sure|unsure|unreadable".
Skips crops that already have a Claude draft.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from textnorm import ROOT, clean  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("index", type=Path)
ap.add_argument("readings", type=Path)
ap.add_argument("--split", default="train")
a = ap.parse_args()
idx = dict(line.split("\t") for line in a.index.read_text().splitlines())
out = ROOT / "rec_data" / a.split / "claude_drafts.tsv"
have = {line.split("\t")[0] for line in out.read_text().splitlines()} if out.exists() else set()
counts, new = Counter(), []
for line in a.readings.read_text().splitlines():
    num, text, how = line.split("\t")
    assert how in ("sure", "unsure", "unreadable"), line
    crop = idx[num]
    if crop not in have:
        new.append(f"{crop}\t{clean(text) if how != 'unreadable' else ''}\t{how}\n")
        counts[how] += 1
with open(out, "a") as f:
    f.writelines(new)
print(f"added {len(new)}: {dict(counts)}; total drafts now {len(have) + len(new)}")
