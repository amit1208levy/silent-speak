"""Teaches the visual encoder to write down sounds, from many people talking.

The authors' encoder was trained to give English words. The few minutes of
one person's recordings are too little to teach it what sounds are, so it
learns that here first, from a few hours of about ninety people: VoxCeleb2
(Chung et al., 2018, CC BY 4.0), as mouth crops with transcripts in the AVYT
collection on Hugging Face. English sounds go under the names Hebrew gives
them; the few sounds Hebrew does not have get outputs of their own, dropped at
the end. The result holds nothing of the person: run once, for everyone
(`python -m silentspeak.deep prepare`; about 1.2 GB to download, and half an
hour for each of the two encoders on four cores).
"""

from __future__ import annotations

import logging
import random
import re
import tarfile
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from . import sounds
from .deep import HOME, STEPS, Sample, SoundNet, authors_encoder, fetch, fit, vary

log = logging.getLogger("silentspeak")

SHARD = {
    "url": "https://huggingface.co/datasets/nguyenvulebinh/AVYT/resolve/e6c6bf6f40e698b82215d269cfc0a0d65a7a2372"
           "/vox2/vox2-dev-000000.tar",
    "sha256": "94f3d9697f38801262359d739329319c3e1a97757f285b246c7efe137c78026e",
}
ONLY_ENGLISH = "ɹθæə"                  # r as in red, th, a as in cat, and the vowel of "the"
OUTPUTS = [*sounds.OUTPUTS, *ONLY_ENGLISH]
NUMBER = {s: i + 1 for i, s in enumerate(OUTPUTS)}

# The sounds of ios/tools/make_en_sounds.py, by the names Hebrew has for them.
HEBREW = {
    "ɑ": "a", "æ": "æ", "ʌ": "ə", "ə": "ə", "ɔ": "o", "ɷ": "aw", "ɐ": "aj", "ɛ": "e", "ɝ": "əɹ", "ɘ": "ej", "ɪ": "i",
    "ɵ": "ow", "ɞ": "oj", "ʊ": "u", "ð": "θ", "θ": "θ", "ŋ": "n", "r": "ɹ",
    **{s: s for s in "iubʧdfghʤklmnpsʃtvwjzʒ"},
}


def say(text: str, lexicon: dict[str, str]) -> list[str] | None:
    """The sounds of each word of an English text, or None when a word is unknown."""
    out = []
    for w in re.sub("[^a-z' ]", " ", text.lower()).replace("'", "").split():
        if w not in lexicon:
            return None
        out.append("".join(HEBREW[s] for s in lexicon[w]).replace("ts", "ʦ"))
    return out or None


@dataclass
class Talk:
    speaker: str
    sounds: list[str]
    frames: int
    at: tuple[int, int]                # where its video is in the archive


def talks(shard: Path, lexicon: dict[str, str]) -> list[Talk]:
    """The usable clips of an archive: 2 to 12 seconds, every word known, said at a human speed."""
    parts: dict[str, dict] = defaultdict(dict)
    with tarfile.open(shard) as t:
        for m in t:
            name, _, kind = m.name.partition(".")
            if not m.isfile():
                continue
            if kind == "video":
                parts[name][kind] = (m.offset_data, m.size)
            elif kind in ("label", "sample_id", "length") and m.size < 5000:
                parts[name][kind] = t.extractfile(m).read().decode("utf-8", "replace")
    out = []
    for name in sorted(parts):
        p = parts[name]
        if len(p) < 4 or not p["length"].strip().isdigit():
            continue
        frames, said = int(p["length"]), say(p["label"], lexicon)
        if said and 50 <= frames <= 300 and 0.25 < len(" ".join(said)) / frames < 0.95:
            out.append(Talk(p["sample_id"].split("/")[0], said, frames, p["video"]))
    return out


def spread(found: list[Talk], hours: float, seed: int = 0) -> list[Talk]:
    """About so many hours of them, from every speaker in turn."""
    rng, by = random.Random(seed), defaultdict(list)
    for t in found:
        by[t.speaker].append(t)
    for ts in by.values():
        rng.shuffle(ts)
    out, left = [], hours * 3600 * 25
    while left > 0 and any(by.values()):
        for speaker in sorted(by):
            if by[speaker] and left > 0:
                out.append(by[speaker].pop())
                left -= out[-1].frames
    return out


def mouths(video: bytes) -> np.ndarray | None:
    """The frames of a small mp4 of 96 x 96 mouth crops at 25 a second, or None when it is something else."""
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(video)
        f.flush()
        cap = cv2.VideoCapture(f.name)
        fps, frames = cap.get(cv2.CAP_PROP_FPS), []
        while len(frames) < 1000:
            ok, x = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY))
        cap.release()
    x = np.stack(frames) if frames else np.zeros((0, 0, 0))
    return x if x.shape[1:] == (96, 96) and abs(fps - 25) < 0.1 else None


def hebrew_only(net: SoundNet) -> SoundNet:
    """The network without the outputs of the sounds only English has. ח and ר,
    which English does not have, start from its own sounds of the throat."""
    out = SoundNet(net.encoder, width=net.norm.normalized_shape[0])
    out.norm.load_state_dict(net.norm.state_dict())
    with torch.no_grad():
        for new, old in ((out.out.weight, net.out.weight), (out.out.bias, net.out.bias)):
            rows = old.view(STEPS, net.outputs, -1)[:, :out.outputs].clone()
            for s in "χr":
                rows[:, sounds.NUMBER[s]] = rows[:, [sounds.NUMBER[k] for k in "khg"]].mean(1)
            new.copy_(rows.reshape(new.shape))
    return out.eval()


def prepare(name: str, hours: float = 3.5, epochs: int = 3, device: str = "cpu", progress=print) -> SoundNet:
    """One of the authors' encoders, writing sounds. Kept in HOME for the next time."""
    kept = HOME / f"sounds_{name}.pt"
    if kept.exists():
        net = SoundNet(authors_encoder(name))
        net.load_state_dict(torch.load(kept, map_location="cpu", weights_only=True))
        return net.eval()
    shard = fetch(SHARD["url"], SHARD["sha256"], HOME / "many_people.tar")
    chosen = spread(talks(shard, sounds.tool("make_en_sounds").dictionary()), hours)
    progress(f"{len(chosen)} clips of {len({t.speaker for t in chosen})} people")
    net, samples = SoundNet(authors_encoder(name), len(OUTPUTS) + 1).to(device), []
    with open(shard, "rb") as f:
        for i, t in enumerate(chosen):
            f.seek(t.at[0])
            x, rng = mouths(f.read(t.at[1])), random.Random(i)
            y = [NUMBER[s] for s in " ".join(t.sounds)]
            if x is None or len(y) >= STEPS * len(x):
                continue
            if rng.random() < 0.5:
                x = vary(x, rng)
            samples.append(Sample([net.look(x[:, :, ::-1] if rng.random() < 0.5 else x).half().cpu()], y))
            if i % 200 == 199:
                progress(f"  {i + 1} clips seen")
    fit(net, samples, epochs, 3e-4, 3e-3, decay=0.9, progress=lambda e, n, loss: progress(f"  {e}/{n} loss {loss:.2f}"))
    net = hebrew_only(net)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, kept)
    return net
