"""The deep reader: the whole visual encoder tuned to one person's lips.

personal.py leaves the big encoder as it is and trains a small network on top
of it: a minute on a laptop. This goes as far as one person's recordings allow,
and takes a computer a few hours the first time and half an hour after that:

1. prepare  The encoder learned to read English words. It first learns to write
            down sounds instead, from a few hours of many people talking
            (VoxCeleb2), under the names Hebrew gives the sounds.
2. train    All twelve of its layers above the image layers are then tuned on
            the person's own recordings: each shown in many variations, and
            cut and joined into sentences nobody said. Two encoders that were
            trained apart learn it, and read together.
3. read     A beam search (wordbeam.py) finds the sentences of real words that
            fit the sounds best; with --judge a large Hebrew language model
            steers it.

    python -m silentspeak.deep prepare                 once, for every person
    python -m silentspeak.deep train EXPORT.zip        the app's "export to a computer"
    python -m silentspeak.deep test EXPORT.zip         on the sentences kept for testing
    python -m silentspeak.deep install MODEL.pt        a model trained elsewhere (train --to MODEL.pt)
    python -m silentspeak.deep read VIDEO [VIDEO ...]

The encoders' weights are the authors' (Auto-AVSR) and for non-commercial use
only. A person's model is kept encrypted, like their recordings (store.py).
"""

from __future__ import annotations

import argparse
import copy
import inspect
import io
import logging
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from . import sounds
from .coach import load_bank
from .engine import ROOT, LipReader, mouth_crops, to_tensor
from .store import Vault, _owner_only, _write_atomic, load_key
from .textnorm import errors, normalize
from .wordbeam import Lexicon, OwnWords, Weights, WordModel, pronunciations, read

log = logging.getLogger("silentspeak")

HOME = Path(os.environ.get("SILENTSPEAK_DATA", ROOT / "data")) / "deep"
WORD_MODEL = HOME / "he_words.npz"
MODEL = HOME / "he.bin"                # the person's model, encrypted

SEEN = 512                             # numbers per frame out of the encoder's image layers
WIDTH = 768                            # and out of the encoder
STEPS = 2                              # outputs per video frame: fast speech has more than one sound in 1/25 s
BATCH = 1100                           # frames in a training step
SURE = -1.3                            # a known sentence was said: log P per sound, against the network's own guess


# ------------------------------------------------------------------ recordings

@dataclass
class Clip:
    crops: np.ndarray                  # (frames, 96, 96) grey, 25 a second
    text: str
    sounds: list[str]                  # of each word
    test: bool = False
    date: str = ""

    @property
    def words(self) -> list[str]:
        return normalize(self.text).split()


def read_export(path: str | Path, vowels=None) -> list[Clip]:
    """The recordings of an export of the app, with how each word was said."""
    out = []
    for c in sounds.tool("read_export").clips(str(path)):
        said = sounds.of_text(c["text"], vowels)
        if any(said) and len(sounds.encode(said)) < STEPS * len(c["frames"]):
            out.append(Clip(c["frames"], str(c["text"]), said, bool(c["test"]), str(c["date"])))
    return out


# ------------------------------------------------------------------ variations

def vary(crops: np.ndarray, rng: random.Random) -> np.ndarray:
    """The same words as another take might look: said faster or slower, the
    head tilted or nearer, another light or focus."""
    T = len(crops)
    at = np.linspace(0, T - 1, max(8, round(T / rng.uniform(0.8, 1.2))))
    if rng.random() < 0.5:
        x = crops[at.round().astype(int)].astype(np.float32)
    else:
        a = at.astype(int)
        b, w = np.minimum(a + 1, T - 1), (at - a)[:, None, None]
        x = (crops[a] * (1 - w) + crops[b] * w).astype(np.float32)
    move = cv2.getRotationMatrix2D((47.5, 47.5), rng.uniform(-8, 8), rng.uniform(0.9, 1.1))
    move[:, 2] += rng.uniform(-4, 4), rng.uniform(-4, 4)
    gamma, contrast, light = rng.uniform(0.75, 1.3), rng.uniform(0.8, 1.25), rng.uniform(-20, 20)
    side = rng.uniform(-25, 25) * np.linspace(-1, 1, 96)[None]
    blur, noise = rng.random() < 0.2, rng.uniform(0, 4) if rng.random() < 0.4 else 0.0
    grain = np.random.default_rng(rng.randrange(2**31))
    out = []
    for f in x:
        f = cv2.warpAffine(f, move, (96, 96), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if blur:
            f = cv2.GaussianBlur(f, (0, 0), 0.9)
        f = 255 * np.clip(f / 255, 0, 1) ** gamma
        f = (f - 120) * contrast + 120 + light + side
        if noise:
            f = f + grain.normal(0, noise, f.shape)
        out.append(np.clip(f, 0, 255))
    return np.stack(out).astype(np.float32)


# --------------------------------------------------------------------- network

class SoundNet(nn.Module):
    """The visual encoder, writing sounds: mouth frames -> STEPS log-probabilities per frame."""

    def __init__(self, encoder: nn.Module, outputs: int = len(sounds.OUTPUTS) + 1, width: int = WIDTH):
        super().__init__()
        self.encoder = encoder
        self.outputs = outputs
        self.norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(width, outputs * STEPS)

    def look(self, crops: np.ndarray) -> torch.Tensor:
        """The encoder's image layers, which stay as the authors trained them: (T, 96, 96) -> (T, SEEN)."""
        x = to_tensor(np.ascontiguousarray(crops))[None].to(self.out.weight.device)
        with torch.no_grad(), half(x.device):
            return self.encoder.frontend(x)[0].float()

    def forward(self, seen: torch.Tensor, frames: torch.Tensor, still: bool = False) -> torch.Tensor:
        """seen: (B, T, SEEN), frames: the length of each -> (B, T * STEPS, outputs).

        still: the encoder is not trained in this step (no gradients through it)."""
        mask = None
        if len(frames) > 1 and int(frames.min()) < seen.shape[1]:
            mask = (torch.arange(seen.shape[1], device=seen.device)[None] < frames.to(seen.device)[:, None])[:, None]
        with torch.set_grad_enabled(torch.is_grad_enabled() and not still):
            x = self.encoder.embed(seen)
            x, _ = self.encoder.encoders(x, mask)
            x = self.encoder.after_norm(x[0] if isinstance(x, tuple) else x)
        y = self.out(self.drop(self.norm(x)).float())
        return y.view(y.shape[0], -1, self.outputs).float().log_softmax(-1)


def half(device: torch.device | str):
    """Half precision where the processor has it built in (three times faster), not where it is imitated."""
    kind = torch.device(device).type
    if kind == "cpu":
        try:
            fast = "amx_bf16" in Path("/proc/cpuinfo").read_text()
        except OSError:
            fast = False
    else:
        fast = kind == "cuda"
    return torch.autocast(kind if kind in ("cpu", "cuda") else "cpu", torch.bfloat16, enabled=fast)


class _Dropout(nn.Module):
    """Dropout with random numbers from a pool made once: PyTorch's own spends
    more time on a CPU making them than the network spends on all the rest."""

    pool = torch.empty(0)

    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p <= 0 or x.device.type != "cpu" or x.numel() >= 1 << 24:
            return nn.functional.dropout(x, self.p, self.training)
        if not len(_Dropout.pool):
            _Dropout.pool = torch.rand(1 << 25)
        at = random.randrange(len(_Dropout.pool) - x.numel())
        keep = _Dropout.pool[at:at + x.numel()].view(x.shape) > self.p
        return x * keep.to(x.dtype) / (1 - self.p)


def _quick_dropout(net: nn.Module):
    for name, m in net.named_children():
        if isinstance(m, nn.Dropout):
            setattr(net, name, _Dropout(m.p))
        else:
            _quick_dropout(m)


# -------------------------------------------------------------------- training

@dataclass
class Sample:
    """A clip as the network learns it."""
    views: list[torch.Tensor]          # image-layer outputs of variations of it; the odd ones are mirrored
    target: list[int]                  # its sounds, as model outputs


def views(net: SoundNet, clip: Clip, count: int, seed: int) -> list[torch.Tensor]:
    """The clip as it is, mirrored, and count - 2 variations of it."""
    out = []
    for k in range(count):
        x = clip.crops if k < 2 else vary(clip.crops, random.Random(f"{seed}/{k}"))
        out.append(net.look(x[:, :, ::-1] if k % 2 else x).half())
    return out


def said_at(logprobs: np.ndarray, target: list[int]) -> list[float] | None:
    """When each output of the target was said, as a share of the clip: the
    middle of its stretch on the most likely path, or None when it cannot fit."""
    T, S = len(logprobs), 2 * len(target) + 1
    states = np.zeros(S, int)                                  # blank, sound, blank, sound, … blank
    states[1::2] = target
    p = logprobs[:, states]
    skip = np.zeros(S, bool)                                   # from sound to sound, unless they are the same
    skip[3::2] = [a != b for a, b in zip(target, target[1:])]
    best = np.full(S, -np.inf)
    best[:2] = p[0, :2]
    back = np.zeros((T, S), np.int8)
    for t in range(1, T):
        ways = np.stack([best, np.r_[-np.inf, best[:-1]], np.where(skip, np.r_[-np.inf, -np.inf, best[:-2]], -np.inf)])
        back[t] = ways.argmax(0)
        best = ways[back[t], np.arange(S)] + p[t]
    s = S - 1 if best[S - 1] >= best[S - 2] else S - 2
    if not np.isfinite(best[s]):
        return None
    first, last = [0] * len(target), [-1] * len(target)
    for t in range(T - 1, -1, -1):
        if s % 2:
            first[s // 2] = t
            last[s // 2] = max(last[s // 2], t)
        s -= back[t][s]
    return [(a + b + 1) / 2 / T for a, b in zip(first, last)]


class Joins:
    """Sentences nobody said, from pieces of the clips. A piece ends in the
    middle of a vowel, or of the pause between two words, and the next one
    starts in the middle of the same vowel (or a pause) elsewhere: the lips are
    in the same place there, so the joint looks natural."""

    AT = {sounds.NUMBER[s] for s in " aeiou"}

    def __init__(self, samples: list[Sample], when: list[list[float] | None]):
        self.samples, self.when = samples, when
        self.whole = [i for i, w in enumerate(when) if w]
        self.places = defaultdict(list)
        for i in self.whole:
            y = samples[i].target
            for q in range(2, len(y) - 3):
                if y[q] in self.AT:
                    self.places[y[q]].append((i, q))

    def make(self, rng: random.Random) -> tuple[torch.Tensor, list[int]]:
        length, mirrored = rng.randint(60, 170), rng.randrange(2)
        pieces, target, n = [], [], 0

        def cut(i, start, end):
            nonlocal n
            v = self.samples[i].views
            x = v[rng.randrange(mirrored, len(v), 2)] if len(v) > 1 else v[0]
            x = x[round(start * len(x)):round(end * len(x))]
            pieces.append(x)
            n += len(x)

        i = rng.choice(self.whole)
        words = [0] + [q + 1 for q, s in enumerate(self.samples[i].target) if s == sounds.NUMBER[" "]]
        p = rng.choice(words)
        start = self.when[i][p - 1] if p else 0.0
        while True:
            y, when = self.samples[i].target, self.when[i]
            if n >= length:                                    # enough: to the end of this word
                q = next((q for q in range(p, len(y)) if y[q] == sounds.NUMBER[" "]), len(y))
                cut(i, start, when[q] if q < len(y) else 1.0)
                return torch.cat(pieces), target + y[p:q]
            ahead = [q for q in range(p + 2, min(len(y) - 1, p + 14)) if y[q] in self.places]
            if ahead:
                q = rng.choice(ahead)
                cut(i, start, when[q])
                target += y[p:q + 1]
            else:                                              # to the end of the clip, then another word
                cut(i, start, 1.0)
                target += y[p:]
                if n >= length or not self.places[sounds.NUMBER[" "]]:
                    return torch.cat(pieces), target
                target.append(sounds.NUMBER[" "])
            i, q = rng.choice(self.places[target[-1]])
            p, start = q + 1, self.when[i][q]


def _hide(x: torch.Tensor, rng: random.Random, times: int = 2, longest: int = 12) -> torch.Tensor:
    """Blanks out a few short stretches: the network must do without them."""
    x = x.float().clone()
    for _ in range(times):
        w = rng.randint(0, min(longest, max(1, len(x) // 6)))
        s = rng.randint(0, len(x) - w)
        x[s:s + w] = 0
    return x


@torch.no_grad()
def logprobs(net: SoundNet, seen: list[torch.Tensor]) -> np.ndarray:
    """What the network reads in a clip, averaged over views of it of the same length."""
    net.eval()
    dev = net.out.weight.device
    with half(dev):
        ps = [net(x[None].float().to(dev), torch.tensor([len(x)]))[0].float().cpu() for x in seen]
    return (torch.logsumexp(torch.stack(ps), 0) - math.log(len(ps))).numpy()


def _groups(net: SoundNet, rate: float, head_rate: float, decay: float) -> list[dict]:
    """The lower a layer, the slower it learns: the first ones already see lips well."""
    enc = net.encoder
    layers = [enc.embed, *enc.encoders]
    out = [{"params": [*net.norm.parameters(), *net.out.parameters()], "rate": head_rate, "encoder": False},
           {"params": list(enc.after_norm.parameters()), "rate": rate, "encoder": True}]
    for k, layer in enumerate(layers):
        out.append({"params": list(layer.parameters()), "rate": rate * decay ** (len(layers) - 1 - k), "encoder": True})
    return out


def _batches(lengths: list[int], rng: random.Random, frames: int) -> list[list[int]]:
    """All clips in random groups of like length, up to about `frames` frames a group."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    order = [i for k in range(0, len(order), 24) for i in sorted(order[k:k + 24], key=lambda i: lengths[i])]
    out, group = [], []
    for i in order:
        if group and max(lengths[j] for j in [*group, i]) * (len(group) + 1) > 1.15 * frames:
            out.append(group)
            group = []
        group.append(i)
    out.append(group)
    rng.shuffle(out)
    return out


def fit(net: SoundNet, samples: list[Sample], epochs: int, rate: float, head_rate: float, *, decay: float = 0.85,
        still: int = 0, joined: float = 0.0, join_from: int = 0, seed: int = 0, batch: int = BATCH, progress=None) -> SoundNet:
    """Trains the network on the samples, all but the image layers.

    still: epochs at the start in which only the new output layer learns.
    joined: share of made-up sentences (Joins) from epoch join_from on.
    batch: frames in a training step."""
    rng = random.Random(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    dev = net.out.weight.device
    groups = _groups(net, rate, head_rate, decay)
    for p in net.parameters():
        p.requires_grad_(False)
    for g in groups:
        for p in g["params"]:
            p.requires_grad_(True)
    _quick_dropout(net)
    opt = torch.optim.AdamW([{**g, "lr": 0.0} for g in groups], betas=(0.9, 0.98), weight_decay=0.05, fused=dev.type != "mps")
    ctc = nn.CTCLoss(reduction="none", zero_infinity=True)
    lengths = [len(s.views[0]) for s in samples]
    steps = epochs * len(_batches(lengths, random.Random(0), batch))
    rise, step, joins = max(1, steps // 10), 0, None
    torch.set_flush_denormal(True)                             # tiny numbers slow a CPU down many times
    for epoch in range(epochs):
        if joined and epoch >= join_from and (epoch - join_from) % 6 == 0:
            joins = Joins(samples, [said_at(logprobs(net, s.views[:1]), s.target) for s in samples])
        net.train()
        for m in net.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()                                       # too few clips to measure new averages
        total = count = 0
        for group in _batches(lengths, rng, batch):
            xs, ys = [], []
            for i in group:
                if joins and joins.whole and rng.random() < joined:
                    x, y = joins.make(rng)
                else:
                    x, y = rng.choice(samples[i].views), samples[i].target
                xs.append(_hide(x, rng))
                ys.append(y)
            frames = torch.tensor([len(x) for x in xs])
            size = torch.tensor([len(y) for y in ys])
            up = min(1.0, (step + 1) / rise)
            down = 0.02 + 0.49 * (1 + math.cos(math.pi * min(1.0, max(0, step - rise) / max(1, steps - rise))))
            for g in opt.param_groups:
                g["lr"] = 0.0 if g["encoder"] and epoch < still else g["rate"] * up * down
            with half(dev):
                lp = net(nn.utils.rnn.pad_sequence(xs, batch_first=True).to(dev), frames, still=epoch < still)
            loss = (ctc(lp.cpu().transpose(0, 1), torch.tensor([s for y in ys for s in y]), frames * STEPS, size) / size).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in groups for p in g["params"] if p.grad is not None], 5.0)
            opt.step()
            step += 1
            total += float(loss.detach())
            count += 1
        if progress:
            progress(epoch + 1, epochs, total / count)
    return net.eval()


# ----------------------------------------------------------------------- files

def small(net: SoundNet, base: dict[str, torch.Tensor], rank: int = 64) -> dict:
    """What training changed in the encoder, small enough to send: of each
    matrix's change, its `rank` strongest directions."""
    changed = {}
    for k, v in net.encoder.state_dict().items():
        if k.startswith("frontend.") or not v.is_floating_point():
            continue                                           # these stay as the authors made them
        d = v.float().cpu() - base[k].float()
        flat = d.flatten(1) if d.ndim > 1 else d[None]
        if min(flat.shape) > 2 * rank:
            u, s, w = torch.linalg.svd(flat, full_matrices=False)
            changed[k] = [(u[:, :rank] * s[:rank]).half().contiguous(), w[:rank].half().contiguous()]
        elif bool(d.any()):
            changed[k] = [d.half()]
    head = {k: v.cpu().half() for k, v in net.state_dict().items() if not k.startswith("encoder.")}
    return {"encoder": changed, "head": head}


def grown(saved: dict, encoder: nn.Module) -> SoundNet:
    """The network again, from its small form and the authors' encoder (which it changes)."""
    state = encoder.state_dict()
    for k, parts in saved["encoder"].items():
        d = parts[0].float() if len(parts) == 1 else parts[0].float() @ parts[1].float()
        state[k] = state[k].float() + d.view(state[k].shape)
    encoder.load_state_dict(state)
    net = SoundNet(encoder, width=saved["head"]["norm.weight"].shape[0])
    net.load_state_dict({**{"encoder." + k: v for k, v in state.items()}, **{k: v.float() for k, v in saved["head"].items()}})
    return net.eval()


# --------------------------------------------------------------------- reading

class Judge:
    """A Hebrew language model (DictaLM 3.0, 1.7B, Apache 2.0) that tells how
    natural a sentence is, or the beginning of one: it steers the search
    (wordbeam.read). It reads some of the person's own sentences first, and so
    expects more like them. About 3.5 GB to download and to keep in memory."""

    REPO, REVISION = "dicta-il/DictaLM-3.0-1.7B-Base", "b0bdc0d1b236f60ea99a2b844745d2b3d199ad66"

    def __init__(self, sentences: list[str] = (), device: str = "cpu"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokens = AutoTokenizer.from_pretrained(self.REPO, revision=self.REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.REPO, revision=self.REVISION, dtype=torch.bfloat16, use_safetensors=True).to(device).eval()
        self.after = self._split(".\n")[:1]                    # each sentence is a line of its own
        self.after_these(sentences)

    def after_these(self, sentences: list[str]):
        self.before = self._split("\n" + "".join(t + ".\n" for t in sentences))
        self.known: dict[tuple[str, bool], float] = {}
        self._forget()

    def _split(self, text: str) -> list[int]:
        return self.tokens.encode(text, add_special_tokens=False)

    def __call__(self, texts: list[str], whole: bool = True) -> list[float]:
        """log P of each text as the beginning of a line, or as a whole one."""
        new = [t for t in dict.fromkeys(texts) if (t, whole) not in self.known]
        for i in range(0, len(new), 200):
            some = new[i:i + 200]
            lines = [self._split(t) + (self.after if whole else []) for t in some]
            self.known.update(((t, whole), p) for t, p in zip(some, self._together(lines)))
        return [self.known[t, whole] for t in texts]

    # The sentences of a search mostly begin alike, and are asked about again
    # and again as they grow. They are one tree of tokens, in which each sees
    # only the ones before it on its own line; a token goes through the model
    # once, and what the model made of it is kept for the ones after it.

    def _forget(self):
        from transformers import DynamicCache

        self._place: dict[tuple[int, int], int] = {}           # (entry before, token) -> entry
        self._parent, self._depth = [], []
        self._sees = np.zeros((1024, 1024), bool)              # entry x the ones before it
        self._total = np.zeros(1024)                           # log P of the line up to each entry
        self._hidden = torch.zeros(0)
        self._cache = DynamicCache()
        takes = inspect.signature(type(self.model.model).forward).parameters
        self._keep = "cache" if "cache" in takes else "past_key_values"      # its name before transformers 5.27

    def _together(self, lines: list[list[int]]) -> list[float]:
        if len(self._parent) > 3000:
            self._forget()
        new: list[int] = []
        first = len(self._parent)

        def entry(at: int, t: int) -> int:
            if (at, t) not in self._place:
                n = len(self._parent)
                if n == len(self._sees):
                    self._sees = np.pad(self._sees, (0, n))
                    self._total = np.pad(self._total, (0, n))
                self._place[at, t] = n
                self._parent.append(at)
                self._depth.append(self._depth[at] + 1 if at >= 0 else 0)
                if at >= 0:
                    self._sees[n] = self._sees[at]
                self._sees[n, n] = True
                new.append(t)
            return self._place[at, t]

        ends = []
        for line in lines:
            at = -1
            for t in [*self.before, *line]:
                at = entry(at, t)
            ends.append(at)
        if new:
            self._read(new, first)
        return [float(self._total[e]) for e in ends]

    @torch.no_grad()
    def _read(self, new: list[int], first: int):
        n, dev, dtype = first + len(new), self.model.device, self.model.dtype
        hidden = torch.tensor(~self._sees[first:n, :n])
        mask = torch.zeros(1, 1, len(new), n, dtype=dtype).masked_fill(hidden, torch.finfo(dtype).min)
        token = torch.tensor([new], device=dev)
        out = self.model.model(input_ids=token, attention_mask=mask.to(dev), use_cache=True, **{self._keep: self._cache},
                               position_ids=torch.tensor([self._depth[first:n]], device=dev)).last_hidden_state[0]
        self._hidden = torch.cat([self._hidden.to(out), out]) if first else out
        for i in range(first, n):
            if self._parent[i] < len(self.before) - 1:         # the line's start is given
                self._total[i] = 0.0
        ask = [i for i in range(first, n) if self._parent[i] >= len(self.before) - 1]
        logp = np.zeros(n - first)
        for k in range(0, len(ask), 256):                      # log p of each token after the one before it
            some = ask[k:k + 256]
            lp = self.model.lm_head(self._hidden[torch.tensor([self._parent[i] for i in some])]).float().log_softmax(-1)
            logp[np.array(some) - first] = lp.gather(1, token[0, torch.tensor(some) - first][:, None])[:, 0].cpu().numpy()
        for i in ask:                                          # an entry always comes after the one before it
            self._total[i] = self._total[self._parent[i]] + logp[i - first]


class DeepReader:
    """One person's deep model, ready to read. It takes over the encoders it is given."""

    def __init__(self, person: dict, words: WordModel, encoders: dict[str, nn.Module], device: str = "cpu",
                 judge: Judge | None = None, weights: Weights = Weights()):
        self.nets, left = [], Counter(m["base"] for m in person["members"])
        for m in person["members"]:
            left[m["base"]] -= 1                               # the last one of a kind may take the encoder itself
            encoder = copy.deepcopy(encoders[m["base"]]) if left[m["base"]] else encoders[m["base"]]
            self.nets.append(grown(m, encoder).to(device))
        self.words, self.judge, self.weights = words, judge, weights
        self.own = OwnWords(person["sentences"], words)
        self.known = list(dict.fromkeys([*load_bank("he"), *person["sentences"]]))
        self.lexicon = Lexicon(pronunciations(ways_to_say(words, person["said"]), words, sounds.NUMBER),
                               len(sounds.OUTPUTS) + 1, words.unigram)

    def logprobs(self, crops: np.ndarray) -> np.ndarray:
        """The sounds, averaged over the networks and over the clip and its mirror image."""
        ps = [logprobs(net, [net.look(crops), net.look(crops[:, :, ::-1])]) for net in self.nets]
        return np.logaddexp.reduce(ps, axis=0) - math.log(len(ps))

    def read(self, crops: np.ndarray, top: int = 3) -> dict:
        """text: the most likely sentences of any words, best first; known: the
        sentences of the bank and of the person's recordings that fit best."""
        lp = self.logprobs(crops)
        return {"text": self.sentences(lp, top), "known": self.closest(lp, self.known, top)}

    def sentences(self, lp: np.ndarray, top: int = 3) -> list[str]:
        found = read(lp, self.lexicon, self.words, self.weights, self.own, top=top, judge=self.judge)
        return [r.text for r in found]

    def closest(self, lp: np.ndarray, texts: list[str], top: int = 3) -> list[dict]:
        """Of these sentences, the ones the lips fit best: far surer than free
        reading when it is one of them. Whether it is shows in how much less
        likely its sounds are than the ones the network writes by itself."""
        by_itself = [k for k, before in zip(lp.argmax(1), np.r_[0, lp.argmax(1)[:-1]]) if k and k != before]
        said, x = [], torch.from_numpy(lp).float()[:, None]
        for t in dict.fromkeys(texts):
            y = sounds.encode([self._say(w) for w in normalize(t).split()])
            if 0 < len(y) < len(lp):
                said.append((t, y))
        if not said or not by_itself:
            return []
        fits = []
        for k in range(0, len(said), 128):
            ys = [y for _, y in said[k:k + 128]] + [by_itself]
            fits += nn.functional.ctc_loss(x.expand(-1, len(ys), -1), torch.tensor([c for y in ys for c in y]),
                                           torch.full((len(ys),), len(lp)), torch.tensor([len(y) for y in ys]),
                                           reduction="none").tolist()
            free = fits.pop()
        best = sorted(range(len(said)), key=lambda i: fits[i])[:top]
        return [{"text": said[i][0], "sure": (free - fits[i]) / len(said[i][1]) > SURE} for i in best if math.isfinite(fits[i])]

    @staticmethod
    def _say(word: str) -> str:
        return sounds.word(word)


def ways_to_say(words: WordModel, said: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Every word of the word model with its sounds: as the person says it, and by the dictionary's rules."""
    out = {}
    for w in words.words:
        if w[0] != "<":
            out[w] = Counter({s: 3 * c for s, c in said.get(w, {}).items()})
            if s := sounds.word(w):
                out[w][s] += 1
    return out


# ---------------------------------------------------------- the authors' encoders

SECOND = {                                                     # "vsr_trlrs2lrs3vox2avsp_base", from the authors' model zoo
    "url": "https://drive.usercontent.google.com/download?id=1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_&export=download&confirm=t",
    "sha256": "fbf7cd70ff1c0e694b3030fb779dbb4570f04e4b841d62f9296c229e94878ddb",
}
BASES = ("first", "second")            # trained apart, by the same authors: they err in different places


def fetch(url: str, sha256: str, to: Path) -> Path:
    """A public file, downloaded once and checked."""
    if not to.exists():
        import hashlib
        import urllib.request

        to.parent.mkdir(parents=True, exist_ok=True)
        part, seen = to.with_name(to.name + ".part"), hashlib.sha256()
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 22):
                seen.update(chunk)
                f.write(chunk)
        if seen.hexdigest() != sha256:
            part.unlink()
            raise ValueError("the downloaded file is not the expected one")
        part.replace(to)
    return to


def authors_encoder(name: str) -> nn.Module:
    """One of the two encoders as published: about 1 GB to download the first time."""
    model = LipReader(beam_size=1).model
    if name == "second":
        state = torch.load(fetch(SECOND["url"], SECOND["sha256"], HOME / "second_encoder.pth"), map_location="cpu", weights_only=True)
        places = {"frontend.": "encoder.frontend.", "proj_encoder.": "encoder.embed.0."}
        model.load_state_dict({next((new + k[len(old):] for old, new in places.items() if k.startswith(old)), k): v
                               for k, v in state.items()})
    elif name != "first":
        raise ValueError("unknown encoder")
    return model.encoder.float().eval()


# ------------------------------------------------------------- a person's model

KIND = "silent speak deep reader"
LABEL = "deep/he"                      # what the encrypted file is bound to


def train(clips: list[Clip], start: dict[str, nn.Module], *, seeds: int = 1, epochs: int = 24, count: int = 14,
          device: str = "cpu", progress=print) -> dict:
    """The person's model, from their recordings: one network of each encoder and seed.

    start: name of an encoder -> SoundNet to start from (prepare.py)."""
    members = []
    for name, first in start.items():
        base = authors_encoder(name).state_dict()
        seen = [views(first, c, count, seed=i) for i, c in enumerate(clips)]
        progress(f"{name} encoder: {count} views of {len(clips)} clips")
        samples = [Sample(v, sounds.encode(c.sounds)) for v, c in zip(seen, clips)]
        for seed in range(seeds):
            net = copy.deepcopy(first).to(device)
            fit(net, samples, epochs, 3e-4, 1e-3, joined=0.5, join_from=epochs // 4, seed=seed,
                progress=lambda e, n, loss: progress(f"  {name} {seed + 1}/{seeds}: {e}/{n} loss {loss:.2f}"))
            members.append({"base": name, **small(net, base)})
    said = defaultdict(Counter)
    for c in clips:
        if len(c.words) == len(c.sounds):
            for w, s in zip(c.words, c.sounds):
                said[w][s] += 1
    return {"kind": KIND, "format": 1, "language": "he", "members": members,
            "said": {w: dict(s) for w, s in said.items()}, "sentences": [normalize(c.text) for c in clips],
            "about": {"clips": len(clips), "minutes": round(sum(len(c.crops) for c in clips) / 25 / 60, 1),
                      "trained": time.strftime("%Y-%m-%d")}}


def check(person: dict) -> dict:
    """Raises ValueError unless this is a model this version can read."""
    ok = (isinstance(person, dict) and person.get("kind") == KIND and person.get("format") == 1
          and person.get("members") and all(m.get("base") in BASES for m in person["members"]))
    if not ok:
        raise ValueError("not a deep reading model of this version")
    return person


def pack(person: dict) -> bytes:
    data = io.BytesIO()
    torch.save(check(person), data)
    return data.getvalue()


def save(person: dict, vault: Vault, path: Path | None = None):
    data, path = pack(person), path or MODEL
    path.parent.mkdir(parents=True, exist_ok=True)
    _owner_only(path.parent, 0o700)
    _write_atomic(path, vault.seal(data, LABEL))


def load(vault: Vault, path: Path | None = None) -> dict:
    return check(torch.load(io.BytesIO(vault.open((path or MODEL).read_bytes(), LABEL)), map_location="cpu", weights_only=True))


def open_reader(vault: Vault, device: str = "cpu", judge: bool = False) -> DeepReader:
    person = load(vault)
    encoders = {name: authors_encoder(name) for name in {m["base"] for m in person["members"]}}
    return DeepReader(person, WordModel.load(WORD_MODEL), encoders, device,
                      Judge(person["sentences"][-30:], device) if judge else None)


def test(reader: DeepReader, clips: list[Clip]) -> dict:
    """How much of these clips is read wrong: letters and words, all clips
    together; and how often the right sentence is picked from the known ones
    and all of these."""
    wrong, all_, picked = Counter(), Counter(), 0
    known = list(dict.fromkeys([*map(normalize, reader.known), *(normalize(c.text) for c in clips)]))
    for c in clips:
        lp = reader.logprobs(c.crops)
        best = (reader.sentences(lp, 1) or [""])[0]
        for name, words in (("letters", False), ("words", True)):
            e, n = errors(c.text, best, words)
            wrong[name] += e
            all_[name] += n
        picked += [k["text"] for k in reader.closest(lp, known, 1)] == [normalize(c.text)]
    return {"clips": len(clips), "known": len(known), "picked": picked, **{k: round(wrong[k] / all_[k], 3) for k in all_}}


# ---------------------------------------------------------------- command line

def ready(say):
    """Gets what every person's model needs, once: the word model and the authors' encoders."""
    if not WORD_MODEL.exists():
        from . import make_word_model

        say("the Hebrew word model (a few minutes) …")
        make_word_model.main([])
    for name in BASES:
        say(f"{name} encoder (about 1 GB the first time) …")
        authors_encoder(name)


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(prog="python -m silentspeak.deep", description="A deep reading model of one person's lips.")
    ap.add_argument("--device", default="cpu", help="cpu, mps (Apple GPU) or cuda")
    sub = ap.add_subparsers(dest="do", required=True)
    sub.add_parser("prepare", help="once: the word model, and encoders that write sounds")
    p = sub.add_parser("train", help="a model from an export of the app")
    p.add_argument("export", type=Path)
    p.add_argument("--seeds", type=int, default=1, help="networks per encoder: more read a little better, and slower")
    p.add_argument("--to", type=Path, metavar="MODEL.pt",
                   help="write the model to this file, not encrypted, for `install` on another computer; do not keep it here")
    p = sub.add_parser("test", help="how well the model reads the test sentences of an export")
    p.add_argument("export", type=Path)
    p.add_argument("--judge", action="store_true", help="let the Hebrew language model choose (3.5 GB more)")
    p = sub.add_parser("install", help="keep a model file trained elsewhere, encrypted")
    p.add_argument("model", type=Path)
    p = sub.add_parser("read", help="read the lips in video files")
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--judge", action="store_true", help="let the Hebrew language model choose (3.5 GB more)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    say = lambda text: print(text, flush=True)

    if args.do == "prepare":
        from .prepare import prepare

        ready(say)
        for name in BASES:
            say(f"{name} encoder: learning sounds from many people …")
            prepare(name, device=args.device, progress=say)
        return
    if args.do == "install":
        person = check(torch.load(args.model, map_location="cpu", weights_only=True))
        ready(say)
        save(person, Vault(load_key()))
        say(f"kept, encrypted, in {MODEL}: the file itself is no longer needed")
    elif args.do == "train":
        from .prepare import prepare

        clips = [c for c in read_export(args.export, sounds.vowelizer()) if not c.test]
        if len(clips) < 20:
            sys.exit("record at least 20 sentences first")
        ready(say)
        person = train(clips, {name: prepare(name, device=args.device, progress=say) for name in BASES},
                       seeds=args.seeds, device=args.device, progress=say)
        if args.to:
            _write_atomic(args.to, pack(person))
        else:
            save(person, Vault(load_key()))
        say(f"trained on {person['about']['clips']} recordings ({person['about']['minutes']} minutes) -> {args.to or MODEL}")
    elif args.do == "test":
        clips = [c for c in read_export(args.export) if c.test]
        if not clips:
            sys.exit("this export has no test sentences")
        r = test(open_reader(Vault(load_key()), args.device, args.judge), clips)
        say(f"{r['clips']} test sentences, read freely: {r['words']:.0%} of the words wrong, {r['letters']:.0%} of the letters")
        say(f"picked from {r['known']} known sentences: {r['picked']} of {r['clips']} right")
    elif args.do == "read":
        from .landmarks import FacePoints, read_video

        reader, faces = open_reader(Vault(load_key()), args.device, args.judge), FacePoints()
        for v in args.videos:
            frames = read_video(str(v))
            found = reader.read(mouth_crops(frames, faces(frames)))
            say(f"{v}:")
            for k in found["known"][:1]:
                say(f"  {'you said' if k['sure'] else 'closest known sentence'}: {k['text']}")
            for text in found["text"]:
                say(f"  read freely: {text}")
        faces.close()


if __name__ == "__main__":
    main()
