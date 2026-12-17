"""Personal phrase book: recognise phrases you enrolled, in any language.

The English model's encoder turns lip movement into per-frame features that
describe mouth shapes, not English words. So a phrase mouthed in Hebrew (or any
language) can be recognised by recording it a few times and comparing new
attempts to those recordings with dynamic time warping (DTW).
"""

from __future__ import annotations

import json
import os
import re
import threading
import unicodedata
import uuid
from pathlib import Path

import numpy as np

MAX_LABEL = 80
MAX_PHRASES = 200
MAX_SAMPLES = 10


def clean_label(label: str) -> str:
    if not isinstance(label, str):
        raise ValueError("label must be text")
    label = unicodedata.normalize("NFC", label)
    label = "".join(ch for ch in label if unicodedata.category(ch)[0] != "C")  # no control chars
    label = re.sub(r"\s+", " ", label).strip()
    if not 1 <= len(label) <= MAX_LABEL:
        raise ValueError(f"label must be 1-{MAX_LABEL} characters")
    return label


def dtw_distance(a: np.ndarray, b: np.ndarray, band: float = 0.4) -> float:
    """DTW over cosine distances (features are unit vectors), normalised by n + m.

    Plain-Python inner loop on lists: fast enough for clips of a few seconds.
    """
    n, m = len(a), len(b)
    cost = (1.0 - a @ b.T).tolist()
    w = max(int(band * max(n, m)), abs(n - m) + 1)
    inf = float("inf")
    prev = [0.0] + [inf] * m
    for i in range(1, n + 1):
        row = cost[i - 1]
        cur = [inf] * (m + 1)
        lo, hi = max(1, i - w), min(m, i + w)
        left = inf
        for j in range(lo, hi + 1):
            best = prev[j - 1]
            if prev[j] < best:
                best = prev[j]
            if left < best:
                best = left
            left = row[j - 1] + best
            cur[j] = left
        prev = cur
    return prev[m] / (n + m)


class PhraseBook:
    """Stored in a folder: index.json (labels) and one .npy per recording."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        os.chmod(self.folder, 0o700)  # personal biometric-like data: owner only
        self.index_file = self.folder / "index.json"
        self._lock = threading.Lock()
        self.phrases: dict[str, list[str]] = {}
        if self.index_file.exists():
            self.phrases = json.loads(self.index_file.read_text(encoding="utf-8"))
        self._cache: dict[str, np.ndarray] = {}

    def _save(self):
        tmp = self.index_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.phrases, ensure_ascii=False, indent=1), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.index_file)

    def _load(self, sid: str) -> np.ndarray:
        if sid not in self._cache:
            self._cache[sid] = np.load(self.folder / f"{sid}.npy")
        return self._cache[sid]

    def summary(self) -> list[dict]:
        with self._lock:
            return [{"label": k, "samples": len(v)} for k, v in sorted(self.phrases.items())]

    def add(self, label: str, feats: np.ndarray) -> int:
        label = clean_label(label)
        with self._lock:
            if label not in self.phrases and len(self.phrases) >= MAX_PHRASES:
                raise ValueError("phrase book is full")
            samples = self.phrases.setdefault(label, [])
            if len(samples) >= MAX_SAMPLES:
                raise ValueError("this phrase already has enough recordings")
            sid = uuid.uuid4().hex
            path = self.folder / f"{sid}.npy"
            np.save(path, feats.astype(np.float16))
            os.chmod(path, 0o600)
            samples.append(sid)
            self._save()
            return len(samples)

    def remove(self, label: str) -> bool:
        label = clean_label(label)
        with self._lock:
            sids = self.phrases.pop(label, None)
            if sids is None:
                return False
            for sid in sids:
                (self.folder / f"{sid}.npy").unlink(missing_ok=True)
                self._cache.pop(sid, None)
            self._save()
            return True

    def match(self, feats: np.ndarray, top: int = 3) -> list[dict]:
        """Rank phrases by the mean distance to their two closest recordings (lower is better)."""
        with self._lock:
            items = [(k, list(v)) for k, v in self.phrases.items()]
        scores = []
        for label, sids in items:
            d = sorted(dtw_distance(feats, self._load(s).astype(np.float32)) for s in sids)
            scores.append({"label": label, "distance": round(float(np.mean(d[:2])), 4), "samples": len(sids)})
        scores.sort(key=lambda s: s["distance"])
        if len(scores) > 1:
            # Confidence: how clearly the best phrase beats the runner-up.
            gap = scores[1]["distance"] - scores[0]["distance"]
            scores[0]["margin"] = round(gap, 4)
        return scores[:top]
