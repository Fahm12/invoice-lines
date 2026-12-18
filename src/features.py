"""Tokenisation shared by the Python trainer, the Python scorer and the browser.

One definition, three implementations. If this file and docs/scorer.js drift
apart, tests/test_parity.py fails, because it runs both on the same lines and
compares the probabilities.
"""
from __future__ import annotations

import math
import re

AR_DIGITS = "٠١٢٣٤٥٦٧٨٩"
_DIGIT_MAP = {ord(ch): str(i) for i, ch in enumerate(AR_DIGITS)}
_DIGIT_MAP.update({0x066C: ",", 0x066B: ".", 0x066A: "%"})

WORD_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A\u0671-\u06D3]+|[A-Za-z]+")
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
KEEP_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A\u0671-\u06D3A-Za-z0-9.,:%]")
DATE_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
DATE_DMY = re.compile(r"\d{1,2}/\d{1,2}/\d{4}")


def normalize(text: str) -> str:
    text = text.translate(_DIGIT_MAP)
    return re.sub(r"\s+", " ", text).strip()


def number_tokens(text: str) -> list[str]:
    return NUM_RE.findall(text)


def words(text: str) -> list[str]:
    return [w for w in WORD_RE.findall(text)]


def format_tokens(text: str, original: str) -> list[str]:
    nums = number_tokens(text)
    tokens = [
        "fmt:has_percent" if "%" in text else "fmt:no_percent",
        f"fmt:nnum={min(len(nums), 6)}",
        f"fmt:nwords={min(len(words(text)), 10)}",
        "fmt:has_colon" if ":" in text else "fmt:no_colon",
        "fmt:has_slash" if "/" in text else "fmt:no_slash",
        "fmt:has_dash" if "-" in text else "fmt:no_dash",
        "fmt:arabic_digits" if any(ch in original for ch in AR_DIGITS) else "fmt:latin_digits",
        "fmt:starts_arabic" if text[:1] and "\u0621" <= text[0] <= "\u06D3" else "fmt:starts_other",
    ]
    if DATE_ISO.search(text) or DATE_DMY.search(text):
        tokens.append("fmt:date")
    else:
        tokens.append("fmt:no_date")
    if nums and re.search(r"\d[\d,]*(?:\.\d+)?$", text):
        tokens.append("fmt:ends_number")
    else:
        tokens.append("fmt:ends_text")
    length = len(text)
    tokens.append("fmt:len=short" if length < 18 else "fmt:len=med" if length < 40 else "fmt:len=long")
    return tokens


def char_ngrams(text: str, low: int = 2, high: int = 4) -> list[str]:
    compact = "".join(KEEP_RE.findall(text))
    out = []
    for n in range(low, high + 1):
        for i in range(len(compact) - n + 1):
            out.append(compact[i:i + n])
    return out


def tokens(line: str, mode: str = "full") -> list[str]:
    """mode: words | chars | format | full"""
    text = normalize(line)
    out: list[str] = []
    if mode in ("words", "full"):
        out.extend("w:" + w for w in words(text))
    if mode in ("chars", "full"):
        out.extend("c:" + g for g in char_ngrams(text))
    if mode in ("format", "full"):
        out.extend(format_tokens(text, line))
    return out


def tfidf_vector(token_list: list[str], index: dict[str, int], idf: list[float]) -> list[float]:
    """Sublinear tf, then l2 norm, over the features the model kept."""
    counts = [0.0] * len(idf)
    for token in token_list:
        pos = index.get(token)
        if pos is not None:
            counts[pos] += 1.0
    vector = [(1.0 + math.log(c)) * idf[i] if c > 0 else 0.0 for i, c in enumerate(counts)]
    norm = math.sqrt(sum(v * v for v in vector))
    if norm:
        vector = [v / norm for v in vector]
    return vector
