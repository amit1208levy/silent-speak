"""Is a deep model better with more recordings? Learns from what was recorded
before some day, and reads what was recorded from that day on: lips that the
model never saw, on another day, as in real use.

    python -m silentspeak.measure EXPORT.zip [MORE.zip ..] --read 2027-01-20
        learned from everything before 20 January
    python -m silentspeak.measure EXPORT.zip [MORE.zip ..] --read 2027-01-20 --before 2027-01-10T08
        learned only from what there was before the 10th at 8:00

Both read the same recordings, so their numbers can be compared. Those of
`deep test` cannot, once an export has more test sentences than the one before.
Days and hours are UTC, as in the export. Prints totals only, no sentence.

With --to the model is kept in a file, not encrypted, for `deep phone --from`;
with --model such a file reads, and nothing is trained.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from . import deep, sounds
from .store import _write_atomic
from .textnorm import _edits, errors, normalize


def divided(clips: list[deep.Clip], read: str, before: str | None = None) -> tuple[list[deep.Clip], list[deep.Clip]]:
    """The recordings to learn from, and the ones to read: from `read` on. A
    test sentence is never learned from, and neither is what is read."""
    until = min(before or read, read)
    return [c for c in clips if c.date < until and not c.test], [c for c in clips if c.date >= read]


def written(logprobs: np.ndarray) -> list[int]:
    """The sounds the network writes by itself: the likeliest at every step."""
    best = logprobs.argmax(1).tolist()
    return [s for i, s in enumerate(best) if s and (i == 0 or s != best[i - 1])]


def measure(reader: deep.DeepReader, clips: list[deep.Clip], learned: list[str]) -> dict:
    """What the reader gets wrong in these clips: of the sounds; of the words
    and letters of sentences it did not learn (`learned`), read freely; and how
    often it picks the right sentence, of the ones it knows and all of these."""
    wrong, all_, picked, new = Counter(), Counter(), 0, 0
    known = list(dict.fromkeys([*map(normalize, reader.known), *(normalize(c.text) for c in clips)]))
    learned = set(map(normalize, learned))
    for c in clips:
        lp, text = reader.logprobs(c.crops), normalize(c.text)
        found = [("sounds", _edits(sounds.encode(c.sounds), written(lp)), len(sounds.encode(c.sounds)))]
        if text not in learned:
            new += 1
            best = (reader.sentences(lp, 1) or [""])[0]
            found += [("words", *errors(text, best, True)), ("letters", *errors(text, best, False))]
        for name, e, n in found:
            wrong[name] += e
            all_[name] += n
        picked += [k["text"] for k in reader.closest(lp, known, 1)] == [text]
    return {"clips": len(clips), "new": new, "known": len(known), "picked": picked, **{k: wrong[k] / all_[k] for k in all_}}


def _day(text: str) -> str:
    """As the export writes its dates, or the beginning of one, since they are compared as texts."""
    if datetime.fromisoformat(text).isoformat()[:len(text)] != text:
        raise ValueError(text)                 # argparse then says that it is not a day
    return text


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(prog="python -m silentspeak.measure",
                                 description="How well a deep model reads recordings of a day that it never saw.")
    ap.add_argument("export", type=Path, nargs="+")
    ap.add_argument("--read", type=_day, required=True, metavar="DAY", help="read what was recorded from then on: 2027-01-20")
    ap.add_argument("--before", type=_day, metavar="DAY", help="learn only from what was recorded before then: 2027-01-10T08")
    ap.add_argument("--device", default="cpu", help="cpu, mps (Apple GPU) or cuda")
    ap.add_argument("--to", type=Path, metavar="MODEL.pt", help="keep the model in this file, which is not encrypted")
    ap.add_argument("--model", type=Path, metavar="MODEL.pt", help="read with this model, and train nothing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    say = lambda text: print(text, flush=True)
    length = lambda clips: f"{len(clips)} recordings ({sum(len(c.crops) for c in clips) / 25 / 60:.1f} minutes)"

    learn, read = divided(deep.read_exports(args.export, sounds.vowelizer()), args.read, args.before)
    if not read:
        sys.exit("nothing was recorded from that day on")
    if args.model:
        person, encoder = deep.check(torch.load(args.model, map_location="cpu", weights_only=True)), deep.ready(say)
    else:
        if len(learn) < 20:
            sys.exit("fewer than 20 recordings to learn from before then")
        say(f"learning from {length(learn)}")
        person = deep.train(learn, deep.ready(say), device=args.device, progress=say)
        if args.to:
            _write_atomic(args.to, deep.pack(person))
        encoder = deep.published_encoder()     # training changed the other one
    say(f"reading {length(read)}")
    reader = deep.DeepReader(person, deep.WordModel.load(deep.WORD_MODEL), encoder, args.device)
    r = measure(reader, read, person["sentences"])
    say(f"sounds wrong: {r['sounds']:.1%}")
    if r["new"]:
        say(f"{r['new']} sentences that it did not learn, read freely: {r['words']:.0%} of the words wrong, {r['letters']:.0%} of the letters")
    say(f"picked from {r['known']} known sentences: {r['picked']} of {r['clips']} right")


if __name__ == "__main__":
    main()
