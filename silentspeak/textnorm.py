"""Text normalisation for training targets, and accuracy metrics.

Lips show sounds, not spelling, so targets are kept simple: letters, digits and
single spaces. Hebrew niqqud and cantillation marks are removed; final letter
forms are kept (they mark word ends).
"""

from __future__ import annotations

import re
import unicodedata

_HEB_MARKS = re.compile(r"[\u0591-\u05C7]")  # cantillation and niqqud
_GERESH = re.compile(r"[\u05F3\u05F4'\"״׳]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = _HEB_MARKS.sub("", text)
    text = _GERESH.sub("", text)
    text = text.lower()
    text = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def is_rtl(text: str) -> bool:
    return any("\u0590" <= ch <= "\u05FF" for ch in text)


def _edits(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    """Character error rate (spaces count), 0 = perfect. Can exceed 1."""
    ref, hyp = normalize(ref), normalize(hyp)
    return _edits(list(ref), list(hyp)) / max(len(ref), 1)


def wer(ref: str, hyp: str) -> float:
    ref, hyp = normalize(ref).split(), normalize(hyp).split()
    return _edits(ref, hyp) / max(len(ref), 1)


def errors(ref: str, hyp: str, words: bool) -> tuple[int, int]:
    """(edit count, reference length): for corpus-level rates."""
    ref, hyp = normalize(ref), normalize(hyp)
    a, b = (ref.split(), hyp.split()) if words else (list(ref), list(hyp))
    return _edits(a, b), max(len(a), 1)
