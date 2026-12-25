"""Builds the Hebrew word model of the deep reader: how likely each word is
after the two before it (a trigram model, interpolated modified Kneser-Ney),
from OpenSubtitles 2018 (OPUS), a large body of everyday spoken Hebrew.

    python -m silentspeak.make_word_model [OUT.npz]

Downloads the first 420 MB of the corpus (about 138 million words), takes a few
minutes and about 7 GB of memory. The corpus: http://www.opensubtitles.org/,
via https://opus.nlpl.eu/OpenSubtitles-v2018.php (Lison & Tiedemann, 2016).
"""

from __future__ import annotations

import hashlib
import re
import sys
import urllib.request
import zlib
from pathlib import Path

import numpy as np

from .engine import ROOT

URL = "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/he.txt.gz"
TAKE = 420_000_000          # bytes of the packed corpus, and what they must be
SHA256 = "a817757de556c6fc32f1c765f6efe7ed70c8b7c34685d528c3957a9fd5798ad9"
MIN_COUNT = 20              # a word seen less often is not in the vocabulary
KEEP2, KEEP3 = 2, 3         # word pairs and triples seen less often are left to the shorter history

_MARKS = re.compile(r"[\u0591-\u05c7\u05F3\u05F4'\"]")
_OTHER = re.compile(r"[^\u05d0-\u05ea0-9a-zA-Z]+")
_END = re.compile(r"[.!?…]+|- ")
_HEBREW = re.compile(r"[\u05d0-\u05ea ]+")


def sentences(chunks):
    """Packed corpus -> normalised Hebrew sentences of two words or more."""
    unpack, rest, before = zlib.decompressobj(31), b"", None
    for chunk in chunks:
        rest += unpack.decompress(chunk)
        lines = rest.split(b"\n")
        rest = lines.pop()
        for line in lines:
            for s in _END.split(line.decode("utf-8", "ignore")):
                s = _OTHER.sub(" ", _MARKS.sub("", s)).strip()
                if " " in s and s != before and _HEBREW.fullmatch(s):
                    before = s
                    yield s


def download(url: str = URL, take: int = TAKE, sha256: str = SHA256):
    """The first part of a public file, piece by piece; raises after the last one if it was not the expected file."""
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{take - 1}"})
    left, seen = take, hashlib.sha256()
    with urllib.request.urlopen(req, timeout=60) as r:
        while left > 0 and (chunk := r.read(min(1 << 22, left))):
            left -= len(chunk)
            seen.update(chunk)
            yield chunk
    if seen.hexdigest() != sha256:
        raise ValueError("the downloaded file is not the expected one")


def _discounts(counts: np.ndarray) -> np.ndarray:
    """Chen and Goodman's three discounts, for counts of 1, 2 and 3 or more."""
    n = [max(int((counts == k).sum()), 1) for k in (1, 2, 3, 4)]
    y = n[0] / (n[0] + 2 * n[1])
    d = np.array([0.0, 1 - 2 * y * n[1] / n[0], 2 - 3 * y * n[2] / n[1], 3 - 4 * y * n[3] / n[2]])
    return np.clip(d, 0.0, [0.0, 0.99, 1.99, 2.99])


def _groups(ctx: np.ndarray):
    """Runs of equal values in a sorted array: (their values, start of each, index of the run of each item)."""
    new = np.r_[True, ctx[1:] != ctx[:-1]]
    return ctx[new], np.flatnonzero(new), np.cumsum(new) - 1


def estimate(ids: np.ndarray, V: int, bos: int, keep2: int = KEEP2, keep3: int = KEEP3) -> dict[str, np.ndarray]:
    """The model from word numbers, each sentence as <s> ... </s> (whose
    numbers are bos and bos + 1): log-probabilities and back-off weights."""
    follows = ids[1:] != bos                                   # a pair inside one sentence
    k2raw = (ids[:-1].astype(np.int64) * V + ids[1:])[follows]
    pair2, raw2 = np.unique(k2raw, return_counts=True)
    del k2raw
    inside = (ids[1:-1] != bos) & (ids[2:] != bos)
    k3 = ((ids[:-2].astype(np.int64) * V + ids[1:-1]) * V + ids[2:])[inside]
    tri, c3 = np.unique(k3, return_counts=True)
    del k3

    # Lower orders count in how many different histories a word was seen,
    # not how often (except after <s>, which has no history).
    left = np.zeros(len(pair2), np.int64)
    np.add.at(left, np.searchsorted(pair2, tri % (V * V)), 1)
    c2 = np.where(pair2 // V == bos, raw2, left)
    seen = c2 > 0
    pair2, c2, raw2 = pair2[seen], c2[seen], raw2[seen]
    c1 = np.bincount(pair2 % V, minlength=V).astype(np.float64)

    # One word: shared with an even spread over the vocabulary.
    d = _discounts(c1[c1 > 0].astype(np.int64))
    total = c1.sum()
    take = d[np.minimum(c1, 3).astype(int)]
    p1 = (c1 - take) / total + take.sum() / total / V

    def order(keys, counts, lower, kept):
        ctx, start, group = _groups(keys // V)
        disc = _discounts(counts)
        cut = disc[np.minimum(counts, 3)]
        total = np.add.reduceat(counts.astype(np.float64), start)
        gamma = np.add.reduceat(cut, start) / total
        p = (counts - cut) / total[group] + gamma[group] * lower
        # What is left for the words not kept goes to the shorter history.
        mass = np.maximum(1 - np.bincount(group, p * kept, len(ctx)), 1e-6)
        rest = np.maximum(1 - np.bincount(group, lower * kept, len(ctx)), 1e-6)
        return ctx, mass / rest, p

    kept2, kept3 = raw2 >= keep2, c3 >= keep3
    ctx1, bow1, p2 = order(pair2, c2, p1[pair2 % V], kept2)
    back1 = np.ones(V)
    back1[ctx1] = bow1

    def two(b, w):                                             # p(w | b) as it will be read
        key = b * V + w
        i = np.minimum(np.searchsorted(pair2, key), len(pair2) - 1)
        hit = (pair2[i] == key) & kept2[i]
        return np.where(hit, p2[i], back1[b] * p1[w])

    b, w = (tri // V) % V, tri % V
    ctx2, bow2, p3 = order(tri, c3, two(b, w), kept3)
    pairs = np.union1d(pair2[kept2], ctx2[np.bincount(np.searchsorted(ctx2, tri // V), kept3, len(ctx2)) > 0])
    pb, pw = pairs // V, pairs % V
    back2 = np.ones(len(pairs))
    i = np.minimum(np.searchsorted(ctx2, pairs), len(ctx2) - 1)
    hit = ctx2[i] == pairs
    back2[hit] = bow2[i[hit]]
    f = np.float32
    return {"uni": np.log(p1).astype(f), "ubo": np.log(back1).astype(f), "bk": pairs,
            "bp": np.log(two(pb, pw)).astype(f), "bb": np.log(back2).astype(f),
            "tk": tri[kept3], "tp": np.log(p3[kept3]).astype(f)}


def build(lines, extra=(), min_count: int = MIN_COUNT, keep2: int = KEEP2, keep3: int = KEEP3) -> dict[str, np.ndarray]:
    """Sentences (and words to have in the vocabulary however rare) -> the model."""
    number: dict[str, int] = {}
    flat, starts, n = [], [], 0
    block: list[int] = []
    for s in lines:
        starts.append(n)
        for w in s.split():
            block.append(number.setdefault(w, len(number)))
            n += 1
        if len(block) > 1 << 22:
            flat.append(np.array(block, np.int32))
            block = []
    flat.append(np.array(block, np.int32))
    raw = np.concatenate(flat)
    del flat
    seen = np.bincount(raw, minlength=len(number))
    names = list(number)
    keep = [i for i in np.argsort(-seen, kind="stable") if seen[i] >= min_count]
    words = [names[i] for i in keep]
    have = set(words)
    words += [w for w in dict.fromkeys(extra) if w not in have]
    vocab = words + ["<unk>", "<s>", "</s>"]
    unk, bos = len(words), len(words) + 1
    new = np.full(len(number), unk, np.int32)
    new[keep] = np.arange(len(keep), dtype=np.int32)
    index = {w: i for i, w in enumerate(words)}
    for w, i in number.items():                                # rare in the corpus, but asked for
        if new[i] == unk and w in index:
            new[i] = index[w]
    # Room for <s> before and </s> after every sentence.
    starts = np.array(starts, np.int64)
    ids = np.empty(len(raw) + 2 * len(starts), np.int32)
    sentence = np.zeros(len(raw), np.int64)
    sentence[starts[1:]] = 1
    np.cumsum(sentence, out=sentence)
    ids[np.arange(len(raw)) + 2 * sentence + 1] = new[raw]
    at = starts + 2 * np.arange(len(starts))
    ids[at] = bos
    ids[np.r_[at[1:] - 1, len(ids) - 1]] = bos + 1
    del raw, sentence
    model = estimate(ids, len(vocab), bos, keep2, keep3)
    model["words"] = np.array("\n".join(vocab))
    return model


def main(argv: list[str] | None = None) -> None:
    from .deep import WORD_MODEL

    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0]) if argv else WORD_MODEL
    listed = [l.split()[0] for l in (ROOT / "sentences" / "he_words.txt").read_text(encoding="utf-8").splitlines()
              if l.strip() and not l.startswith("#")]
    print("downloading and reading the corpus …", flush=True)
    model = build(sentences(download()), listed)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **model)
    print(f"{len(str(model['words']).split(chr(10)))} words, {len(model['bk'])} pairs, {len(model['tk'])} triples -> {out}")


if __name__ == "__main__":
    main()
