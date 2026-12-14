"""Shared text clean-up and character dictionary.

Labels (label_tool.py) and model predictions (eval_rec.py) must go through the same
clean() before comparing, or CER counts invisible differences as errors.
"""
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DICT_PATH = ROOT / "PaddleOCR" / "ppocr" / "utils" / "dict" / "ppocrv5_devanagari_dict.txt"
ZW = {"‌", "‍", "﻿"}  # ZWNJ, ZWJ, BOM


def clean(text: str) -> str:
    """NFC, drop zero-width joiners/BOM, collapse whitespace. Digits are kept as written."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch for ch in text if ch not in ZW)
    return " ".join(text.split())


def load_dict() -> set[str]:
    """Characters the recognizer can output (space is always allowed: use_space_char)."""
    chars = {line.rstrip("\n") for line in DICT_PATH.read_text(encoding="utf-8").splitlines()}
    chars.discard("")
    return chars | {" "}
