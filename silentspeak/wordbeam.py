"""From sounds to sentences: a CTC beam search in which every word must be a
real word, weighed by a trigram model of the language (make_word_model.py) and
by the person's own sentences. A bigger language model can steer it (deep.py).

The same idea as the app's FreeReading.swift, with a much wider search, a word
model that looks two words back, and several ways to say a word. The inner loop
is compiled by numba.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

NEVER = -1e30
SPACE = 1                      # model outputs: 0 the CTC blank, 1 the space, then the sounds


class WordModel:
    """Words and log p(word | the two words before), as sorted tables."""

    def __init__(self, tables: dict[str, np.ndarray]):
        self.words = str(tables["words"]).split("\n")
        self.number = {w: i for i, w in enumerate(self.words)}
        self.unigram = tables["uni"]
        self._tables = tuple(tables[k] for k in ("uni", "ubo", "bk", "bp", "bb", "tk", "tp"))
        self.start, self.end = self.number["<s>"], self.number["</s>"]

    @classmethod
    def load(cls, path: Path | str) -> "WordModel":
        with np.load(path, allow_pickle=False) as z:
            return cls({k: z[k] for k in z.files})

    @property
    def tables(self) -> tuple:
        return (np.int64(len(self.words)), *self._tables)


class Lexicon:
    """A tree of the ways to say each word.

    said: (word number, its sounds as model outputs, log-probability of saying it so).
    """

    def __init__(self, said: list[tuple[int, list[int], float]], outputs: int, unigram: np.ndarray):
        children, ends = [np.full(outputs, -1, np.int32)], [[]]
        for word, sounds, logp in said:
            node = 0
            for s in sounds:
                if children[node][s] < 0:
                    children[node][s] = len(children)
                    children.append(np.full(outputs, -1, np.int32))
                    ends.append([])
                node = children[node][s]
            ends[node].append((word, logp))
        for e in ends:
            e.sort(key=lambda x: -(unigram[x[0]] + x[1]))
        self.child = np.stack(children)
        self.first = np.cumsum([0] + [len(e) for e in ends]).astype(np.int64)
        self.word = np.array([w for e in ends for w, _ in e], np.int32)
        self.logp = np.array([p for e in ends for _, p in e], np.float32)
        # The best word still possible below each node: a guide inside a word.
        best = np.full(len(ends), -1e9, np.float32)
        for node in range(len(ends) - 1, -1, -1):      # children come after their parents
            for w, p in ends[node]:
                best[node] = max(best[node], unigram[w] + p)
            below = self.child[node][self.child[node] >= 0]
            if len(below):
                best[node] = max(best[node], best[below].max())
        self.best = best


@dataclass(frozen=True)
class Weights:
    """How much words count against sounds (chosen on held-out recordings)."""
    language: float = 0.6       # multiplies log p(word)
    word: float = 1.0           # added per word: without it fewer, longer words always win
    own: float = 0.0            # share of the person's own sentences in p(word | the word before)
    blank: float = 0.0          # taken off the blank's log-probability: the network writes too few sounds
    judge: float = 0.4          # with a judge: multiplies its log p(sentence)
    less: float = 0.6           # and this share of the word model's part is taken away
    every: int = 25             # model outputs between two questions to it
    ask: int = 120              # hypotheses it is asked about


class OwnWords:
    """Which word follows which in the person's own sentences."""

    def __init__(self, texts: list[str], words: WordModel):
        pairs, before = Counter(), Counter()
        size = len(words.words)
        for t in texts:
            prev = words.start
            for w in t.split():
                i = words.number.get(w)
                if i is not None and prev is not None:
                    pairs[prev * size + i] += 1
                    before[prev] += 1
                prev = i
        k, b = sorted(pairs), sorted(before)
        self.tables = (np.array(k or [-1], np.int64), np.array([pairs[x] for x in k] or [0.0], np.float64),
                       np.array(b or [-1], np.int64), np.array([before[x] for x in b] or [1.0], np.float64))


NO_OWN = (np.array([-1], np.int64), np.zeros(1), np.array([-1], np.int64), np.ones(1))


@njit(cache=True)
def _add(a, b):
    """log(exp(a) + exp(b))"""
    if a < b:
        a, b = b, a
    return a if b < -1e20 else a + np.log1p(np.exp(b - a))


@njit(cache=True)
def _find(keys, k):
    lo, hi = 0, len(keys)
    while lo < hi:
        mid = (lo + hi) >> 1
        if keys[mid] < k:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < len(keys) and keys[lo] == k else -1


@njit(cache=True)
def word_logp(w, a, b, size, uni, ubo, bk, bp, bb, tk, tp):
    """log p(w | a b): b is the word just before, a the one before it (-1: none)."""
    back = 0.0
    if a >= 0:
        ab = np.int64(a) * size + b
        i = _find(tk, ab * size + w)
        if i >= 0:
            return float(tp[i])
        j = _find(bk, ab)
        if j >= 0:
            back = float(bb[j])
    i = _find(bk, np.int64(b) * size + w)
    if i >= 0:
        return back + bp[i]
    return back + ubo[b] + uni[w]


@njit(cache=True)
def _word_logp(w, a, b, model, own, share):
    """The same, with a share for the person's own sentences."""
    s = word_logp(w, a, b, *model)
    if share > 0:
        k, c, before, total = own
        x = _find(before, np.int64(b))
        if x >= 0:
            y = _find(k, np.int64(b) * model[0] + w)
            lam = share * total[x] / (total[x] + 2.0)
            s = np.log((1 - lam) * np.exp(s) + lam * (c[y] if y >= 0 else 0.0) / total[x] + 1e-30)
    return s


@njit(cache=True)
def _slot(table, mask, H, N, L, hist, node, last):
    """Where a hypothesis (words so far, place in the tree, last output) is in the table, or goes."""
    key = ((hist * np.int64(1000003) + node) * 31 + last) * np.int64(-7046029254386353131)
    h = (key ^ (key >> 32)) & mask
    while table[h] >= 0:
        q = table[h]
        if H[q] == hist and N[q] == node and L[q] == last:
            break
        h = (h + 1) & mask
    return h


@njit(cache=True)
def _begin(width, start):
    """One empty hypothesis. For each: log P ending in a blank and in a sound,
    its words' score, its place in the tree of sounds, the last output, its
    words (a hash, and an entry of `told`), and its last two words.

    told: a tree of the words so far (each entry a word and the entry before
    it), with the word model's share of the score, and what a judge added."""
    beam = (np.full(width, NEVER), np.full(width, NEVER), np.zeros(width), np.zeros(width, np.int32), np.zeros(width, np.int32),
            np.zeros(width, np.int64), np.full(width, -1, np.int32), np.full(width, -1, np.int32), np.full(width, start, np.int32))
    beam[0][0] = 0.0
    return beam, (np.empty(4096, np.int32), np.empty(4096, np.int32), np.empty(4096), np.empty(4096))


@njit(cache=True)
def _longer(x):
    return np.concatenate((x, np.empty(len(x), x.dtype)))


@njit(cache=True)
def _advance(lp, n, beam, n_told, told, child, first, word_at, word_lp, best, model, own,
             language, per_word, share, width, prune, alike):
    """The hypotheses after some more frames."""
    pb, ps, lm, node, last, hist, said, w1, w2 = beam
    told_word, told_before, told_lm, told_judge = told
    T, C = lp.shape
    room = width * (C + alike + 2)
    mask = (1 << int(np.ceil(np.log2(room * 2)))) - 1
    for t in range(T):
        row = lp[t]
        floor = row.max() - prune
        PB, PS, LM = np.full(room, NEVER), np.full(room, NEVER), np.empty(room)
        N, L = np.empty(room, np.int32), np.empty(room, np.int32)
        H, S = np.empty(room, np.int64), np.empty(room, np.int32)
        W1, W2 = np.empty(room, np.int32), np.empty(room, np.int32)
        table = np.full(mask + 1, -1, np.int32)
        m = 0
        for i in range(n):
            total = _add(pb[i], ps[i])
            for c in range(C):
                if c > 0 and row[c] < floor:
                    continue
                if c == SPACE:                         # the word must be whole
                    if node[i] == 0:
                        continue
                    p = (pb[i] if last[i] == SPACE else total) + row[c]
                    for j in range(first[node[i]], min(first[node[i] + 1], first[node[i]] + alike)):
                        w = word_at[j]
                        nh = (hist[i] * np.int64(1000003) + w + 1) * np.int64(6364136223846793005)
                        h = _slot(table, mask, H, N, L, nh, 0, SPACE)
                        of_word = language * _word_logp(w, w1[i], w2[i], model, own, share)
                        s = lm[i] + word_lp[j] + of_word + per_word
                        if table[h] < 0:
                            if n_told == len(told_word):
                                told_word, told_before = _longer(told_word), _longer(told_before)
                                told_lm, told_judge = _longer(told_lm), _longer(told_judge)
                            told_word[n_told], told_before[n_told] = w, said[i]
                            told_lm[n_told] = of_word + (told_lm[said[i]] if said[i] >= 0 else 0.0)
                            told_judge[n_told] = told_judge[said[i]] if said[i] >= 0 else 0.0
                            table[h] = m
                            LM[m], N[m], L[m], H[m], S[m], W1[m], W2[m] = s, 0, SPACE, nh, n_told, w2[i], w
                            n_told += 1
                            m += 1
                        q = table[h]
                        LM[q] = max(LM[q], s)
                        PS[q] = _add(PS[q], p)
                    continue
                if c == 0:                             # a blank, or the last output held
                    to, out = node[i], last[i]
                else:
                    to, out = child[node[i], c], c
                    if to < 0:
                        continue
                h = _slot(table, mask, H, N, L, hist[i], to, out)
                if table[h] < 0:
                    table[h] = m
                    LM[m], N[m], L[m], H[m], S[m], W1[m], W2[m] = lm[i], to, out, hist[i], said[i], w1[i], w2[i]
                    m += 1
                q = table[h]
                if c == 0:
                    PB[q] = _add(PB[q], total + row[0])
                    if out > 0:
                        PS[q] = _add(PS[q], ps[i] + row[out])
                else:                                  # the same sound twice needs a blank between
                    PS[q] = _add(PS[q], (pb[i] if out == last[i] else total) + row[c])
        score = np.empty(m)
        for q in range(m):
            score[q] = (_add(PB[q], PS[q]) + LM[q] + (language * best[N[q]] if N[q] > 0 else 0.0)
                        + (told_judge[S[q]] if S[q] >= 0 else 0.0))
        n = min(width, m)
        keep = np.argsort(-score)[:n]
        for i in range(n):
            q = keep[i]
            pb[i], ps[i], lm[i], node[i], last[i] = PB[q], PS[q], LM[q], N[q], L[q]
            hist[i], said[i], w1[i], w2[i] = H[q], S[q], W1[q], W2[q]
    return n, (pb, ps, lm, node, last, hist, said, w1, w2), n_told, (told_word, told_before, told_lm, told_judge)


@njit(cache=True)
def _finish(n, beam, told, first, word_at, word_lp, model, own, end, language, per_word, share, alike):
    """Every whole sentence among the hypotheses, best first: (score, log P of
    its sounds, the word model's share, entry of `told`, its last word or -1)."""
    pb, ps, lm, node, last, hist, said, w1, w2 = beam
    R, r = n * alike, 0
    score, sounds, gram = np.empty(R), np.empty(R), np.empty(R)
    before, final = np.empty(R, np.int32), np.empty(R, np.int32)
    for i in range(n):
        p = _add(pb[i], ps[i])
        judged = told[3][said[i]] if said[i] >= 0 else 0.0
        so_far = told[2][said[i]] if said[i] >= 0 else 0.0
        if node[i] == 0:
            if said[i] >= 0:
                stop = language * word_logp(end, w1[i], w2[i], *model)
                score[r], sounds[r], gram[r], before[r], final[r] = p + lm[i] + stop + judged, p, so_far + stop, said[i], -1
                r += 1
            continue
        for j in range(first[node[i]], min(first[node[i] + 1], first[node[i]] + alike)):
            w = word_at[j]
            of_word = language * _word_logp(w, w1[i], w2[i], model, own, share)
            stop = language * word_logp(end, w2[i], w, *model)
            score[r] = p + lm[i] + word_lp[j] + of_word + per_word + stop + judged
            sounds[r], gram[r], before[r], final[r] = p, so_far + of_word + stop, said[i], w
            r += 1
    order = np.argsort(-score[:r])
    return score[:r][order], sounds[:r][order], gram[:r][order], before[:r][order], final[:r][order]


@dataclass
class Reading:
    text: str
    score: float       # sounds and words together
    sounds: float      # log P of the sounds alone
    plain: float       # the score without a judge
    words: float       # the word model's part of it


def read(logprobs: np.ndarray, lexicon: Lexicon, words: WordModel, weights: Weights = Weights(),
         own: OwnWords | None = None, top: int = 1, width: int = 400, prune: float = 11.0, alike: int = 6,
         judge=None) -> list[Reading]:
    """The best sentences for a clip's log-probabilities (frames x outputs).

    width: hypotheses kept at each frame; prune: outputs this far below the
    frame's best are not tried; alike: words that sound the same to try.
    judge(texts, whole): log P of each text as the beginning of a sentence (or
    as a whole one), by a bigger language model. It is asked every half a
    second, so that it steers the search and not only picks from its results."""
    if logprobs.ndim != 2 or not len(logprobs) or not np.isfinite(logprobs).all():
        return []
    lp, w = logprobs.astype(np.float64), weights
    lp[:, 0] -= w.blank
    mine, share = (own.tables, w.own) if own else (NO_OWN, 0.0)
    beam, told = _begin(width, words.start)
    n, n_told, asked = 1, 0, 0

    def text(entry: int, last: int = -1) -> str:
        line = [] if last < 0 else [last]
        while entry >= 0:
            line.append(told[0][entry])
            entry = told[1][entry]
        return " ".join(words.words[k] for k in reversed(line))

    for at in range(0, len(lp), w.every):
        n, beam, n_told, told = _advance(
            lp[at:at + w.every], n, beam, n_told, told, lexicon.child, lexicon.first, lexicon.word, lexicon.logp, lexicon.best,
            words.tables, mine, w.language, w.word, share, width, prune, alike)
        if judge and at + w.every < len(lp):
            new = [k for k in dict.fromkeys(beam[6][:w.ask].tolist()) if k >= asked]     # words since the last time
            for k, said in zip(new, judge([text(k) for k in new], False) if new else []):
                told[3][k] = w.judge * said - w.less * told[2][k]
            asked = n_told
    score, sounds, gram, before, final = _finish(n, beam, told, lexicon.first, lexicon.word, lexicon.logp, words.tables, mine,
                                                 words.end, w.language, w.word, share, alike)
    out: dict[str, Reading] = {}
    for i in range(len(score)):
        t = text(before[i], final[i])
        if t and t not in out:
            plain = score[i] - (told[3][before[i]] if before[i] >= 0 else 0.0)
            out[t] = Reading(t, float(score[i]), float(sounds[i]), float(plain), float(gram[i]))
            if len(out) == (max(top, w.ask) if judge else top):
                break
    found = list(out.values())
    if judge and found:
        for r, said in zip(found, judge([r.text for r in found], True)):
            r.score = r.plain + w.judge * said - w.less * r.words
        found.sort(key=lambda r: -r.score)
    return found[:top]


def pronunciations(counts: dict[str, dict[str, float]], words: WordModel, outputs: dict[str, int],
                   ways: int = 4, share: float = 0.08) -> list[tuple[int, list[int], float]]:
    """Word -> {sounds: how often said so}, as entries of a Lexicon: up to
    `ways` ways to say a word, each with at least `share` of its uses."""
    out = []
    for word, said in counts.items():
        w = words.number.get(word)
        if w is None:
            continue
        total = sum(said.values())
        for sounds, c in sorted(said.items(), key=lambda x: -x[1])[:ways]:
            if c / total >= share and all(s in outputs for s in sounds):
                out.append((w, [outputs[s] for s in sounds], math.log(c / total)))
    return out
