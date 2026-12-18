"""A personal lip-reading model, trained on your own recordings.

The big visual encoder (Auto-AVSR, trained on English) stays fixed: it turns
each video frame of the mouth into 768 numbers. On top of it we train a small
network (2-layer bidirectional GRU) that outputs letters of any alphabet with
CTC. Small enough to train on a laptop CPU in a minute or two, so it can be
retrained from scratch each time new recordings come in.

Two ways to read:
  * free text: the most likely letters (works for sentences never recorded)
  * closest sentence: score every sentence of a list, pick the best (much more
    accurate when what you say is on the list)
"""

from __future__ import annotations

import io
import logging
import math
import random
import time
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from .textnorm import errors, normalize

log = logging.getLogger("silentspeak")


def build_vocab(texts) -> list[str]:
    chars = set()
    for t in texts:
        chars.update(normalize(t))
    chars.discard(" ")
    return [" "] + sorted(chars)  # index 0 is reserved for the CTC blank, so letters start at 1


class Head(nn.Module):
    def __init__(self, n_out: int, d_in: int = 768, d: int = 256, dropout: float = 0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Dropout(0.2), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(dropout))
        self.rnn = nn.GRU(d, d, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d, n_out))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 768) -> log-probs (B, T, n_out)."""
        h = self.inp(x)
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.rnn(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        return self.out(h).log_softmax(-1)


# ------------------------------------------------------------------ augmentation

def augment(f: np.ndarray, rng: random.Random) -> np.ndarray:
    T = len(f)
    rate = rng.uniform(0.85, 1.15)  # speak a bit faster or slower
    n = max(4, int(round(T / rate)))
    f = f[np.linspace(0, T - 1, n).round().astype(int)]
    f = f.copy()
    for _ in range(2):  # hide short stretches of time
        w = rng.randint(0, max(1, len(f) // 10))
        s = rng.randint(0, max(0, len(f) - w))
        f[s:s + w] = 0
    f += np.random.default_rng(rng.randint(0, 2**31)).normal(0, 0.01, f.shape).astype(np.float32)
    return f


# ------------------------------------------------------------------ model wrapper

class PersonalModel:
    def __init__(self, vocab: list[str], head: Head, version: int = 0):
        self.vocab = vocab
        self.head = head.eval()
        self.version = version

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        torch.save({"vocab": self.vocab, "state": self.head.state_dict(), "version": self.version}, buf)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "PersonalModel":
        obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        head = Head(len(obj["vocab"]) + 1)
        head.load_state_dict(obj["state"])
        return cls(obj["vocab"], head, obj["version"])

    def encode_text(self, text: str) -> list[int]:
        idx = {c: i + 1 for i, c in enumerate(self.vocab)}
        return [idx[c] for c in normalize(text) if c in idx]

    @torch.no_grad()
    def logprobs(self, feats: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(feats).float().unsqueeze(0)
        return self.head(x, torch.tensor([len(feats)]))[0]

    def decode(self, lp: torch.Tensor) -> str:
        """Greedy CTC: best symbol per frame, merge repeats, drop blanks."""
        best = lp.argmax(-1).tolist()
        out, prev = [], 0
        for b in best:
            if b != prev and b != 0:
                out.append(self.vocab[b - 1])
            prev = b
        return "".join(out).strip()

    def read(self, feats: np.ndarray) -> str:
        return self.decode(self.logprobs(feats))

    @torch.no_grad()
    def rank(self, feats: np.ndarray, candidates: list[str], top: int = 3, lp: torch.Tensor | None = None) -> list[dict]:
        """Score each candidate sentence by how likely the model finds it."""
        if lp is None:
            lp = self.logprobs(feats)
        T = lp.shape[0]
        cands = [(c, self.encode_text(c)) for c in dict.fromkeys(candidates)]
        cands = [(c, y) for c, y in cands if 0 < len(y) <= T]
        if not cands:
            return []
        out = []
        for i in range(0, len(cands), 256):
            chunk = cands[i:i + 256]
            n = len(chunk)
            targets = torch.cat([torch.tensor(y) for _, y in chunk])
            nll = nn.functional.ctc_loss(
                lp.unsqueeze(1).expand(T, n, -1), targets, torch.full((n,), T), torch.tensor([len(y) for _, y in chunk]),
                reduction="none", zero_infinity=False)
            out += [{"text": c, "nll": float(v)} for (c, _), v in zip(chunk, nll)]
        out = [o for o in out if math.isfinite(o["nll"])]
        out.sort(key=lambda o: o["nll"])
        if out:  # probability among the candidates
            z = np.array([-o["nll"] for o in out])
            p = np.exp(z - z.max())
            p /= p.sum()
            for o, pi in zip(out, p):
                o["p"] = round(float(pi), 3)
        return out[:top]


# ------------------------------------------------------------------ training

def _batches(items, bs, rng):
    items = list(items)
    rng.shuffle(items)
    for i in range(0, len(items), bs):
        yield items[i:i + bs]


def _collate(batch, model_vocab_idx, rng, train):
    xs, ys, xl, yl = [], [], [], []
    for f, text in batch:
        f = augment(f, rng) if train else f
        y = [model_vocab_idx[c] for c in normalize(text) if c in model_vocab_idx]
        xs.append(torch.from_numpy(f).float())
        ys.append(torch.tensor(y, dtype=torch.long))
        xl.append(len(f))
        yl.append(len(y))
    return pad_sequence(xs, batch_first=True), torch.cat(ys), torch.tensor(xl), torch.tensor(yl)


def evaluate(model: PersonalModel, items, candidates: list[str] | None = None) -> dict:
    """Corpus-level CER/WER of free text, and accuracy of picking the right sentence."""
    if not items:
        return {}
    ce = cn = we = wn = hit = 0
    for f, text in items:
        lp = model.logprobs(f)
        hyp = model.decode(lp)
        e, n = errors(text, hyp, words=False); ce += e; cn += n
        e, n = errors(text, hyp, words=True); we += e; wn += n
        if candidates:
            r = model.rank(f, candidates, top=1, lp=lp)
            hit += bool(r) and normalize(r[0]["text"]) == normalize(text)
    out = {"n": len(items), "cer": round(ce / cn, 4), "wer": round(we / wn, 4)}
    if candidates:
        out["sentence_acc"] = round(hit / len(items), 4)
    return out


def fit(train_items, dev_items, vocab: list[str], *, max_seconds: float = 300, max_epochs: int = 200,
        seed: int = 0, progress=None) -> tuple[PersonalModel, dict]:
    """Train a new head. items: (features (T, 768), text). Returns the best model on dev.

    The first epoch runs at a low learning rate and is timed (without its
    first, warm-up step); the rest of the schedule is then sized to finish
    within max_seconds, so a big data set gets
    fewer but complete epochs instead of being cut off halfway.
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    vidx = {c: i + 1 for i, c in enumerate(vocab)}
    head = Head(len(vocab) + 1)
    model = PersonalModel(vocab, head)
    bs = 16 if len(train_items) >= 64 else 8
    steps_per_epoch = math.ceil(len(train_items) / bs)
    # About 1500 optimiser steps whatever the data size: many short epochs for a
    # few recordings, fewer long ones for many. The time budget may cut it further.
    planned = int(min(max_epochs, max(20, math.ceil(1500 / steps_per_epoch))))
    opt = torch.optim.AdamW(head.parameters(), lr=2e-4, weight_decay=1e-2)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    started = time.time()
    state = {"best": math.inf, "best_state": None, "best_epoch": 0}

    def run_epoch(epoch, epochs, sched):
        head.train()
        total = 0.0
        for batch in _batches(train_items, bs, rng):
            x, y, xl, yl = _collate(batch, vidx, rng, train=True)
            loss = ctc(head(x, xl).transpose(0, 1), y, xl, yl)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt.step()
            if sched:
                sched.step()
            total += float(loss.detach()) * len(batch)
            if "warm" not in state:  # the first step also pays for warm-up: time from after it
                state["warm"] = time.time()
        head.eval()
        score = evaluate(model, dev_items)["cer"] if dev_items else total / len(train_items)
        if score < state["best"]:
            state.update(best=score, best_epoch=epoch,
                         best_state={k: v.detach().clone() for k, v in head.state_dict().items()})
        if progress:
            progress(epoch + 1, epochs, score)

    run_epoch(0, planned, None)
    # Size the schedule from the first epoch without its first step, which
    # is slower (warm-up) and would otherwise make the plan too short.
    now = time.time()
    if steps_per_epoch > 1:
        per_epoch = (now - state["warm"]) * steps_per_epoch / (steps_per_epoch - 1)
    else:
        per_epoch = now - started
    per_epoch = max(per_epoch, 1e-3)
    epochs = max(2, min(planned, 1 + int((max_seconds - (now - started)) / per_epoch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=(epochs - 1) * steps_per_epoch, pct_start=0.15)
    for epoch in range(1, epochs):
        run_epoch(epoch, epochs, sched)
    head.load_state_dict(state["best_state"])
    head.eval()
    return model, {"epochs": epochs, "planned_epochs": planned, "best_epoch": state["best_epoch"] + 1,
                   "seconds": round(time.time() - started, 1)}


def is_dev(rec_id: str) -> bool:
    """A fixed tenth of training recordings is held back to choose the best model."""
    return zlib.crc32(rec_id.encode()) % 10 == 0
