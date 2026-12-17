"""Training sessions: which sentence to record next, background training, accuracy.

Splits:
  train  recordings from the Record tab. A fixed tenth (by id) is held back as
         "dev" to pick the best model; it uses sentences that also appear in
         training, so it measures known sentences.
  test   recordings from the Test tab, of sentences that are never used for
         training. They measure what matters: reading something new.
"""

from __future__ import annotations

import logging
import random
import threading
import time
import zlib
from pathlib import Path

from .personal import PersonalModel, build_vocab, evaluate, fit, is_dev
from .store import Profile
from .textnorm import cer, normalize, wer

log = logging.getLogger("silentspeak")

ROOT = Path(__file__).resolve().parent.parent
MIN_TO_TRAIN = 20     # recordings before the first model
AUTO_EVERY = 20       # retrain after this many new recordings
TEST_SHARE = 15       # percent of the sentence bank kept for testing only


def is_test_sentence(text: str) -> bool:
    return zlib.crc32(normalize(text).encode()) % 100 < TEST_SHARE


def load_bank(lang: str) -> list[str]:
    path = ROOT / "sentences" / f"{lang}.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    return list(dict.fromkeys(l.strip() for l in lines if l.strip() and not l.startswith("#")))


class Coach:
    def __init__(self, profile: Profile):
        self.p = profile
        self.bank = load_bank(profile.lang)
        self.model: PersonalModel | None = None
        self.status = {"state": "idle"}
        self._lock = threading.Lock()
        self._rng = random.Random()
        if profile.metrics:
            data = profile.load_model(profile.metrics[-1]["version"])
            if data:
                self.model = PersonalModel.from_bytes(data)

    # ---------------------------------------------------------------- prompts
    def candidates(self) -> list[str]:
        """Sentences the 'closest sentence' reading chooses from: the bank and your
        own training sentences. Never the texts of test recordings, which would
        hand the answer to the test."""
        own = [r["text"] for r in self.p.snapshot() if r["split"] == "train"]
        return list(dict.fromkeys(self.bank + own))

    def prompt(self, split: str, skip: str = "") -> str:
        """The least-recorded sentence of the right kind, at random among equals."""
        pool = [s for s in self.bank if is_test_sentence(s) == (split == "test") and s != skip]
        counts: dict[str, int] = {}
        for r in self.p.snapshot():
            if r["split"] == split:
                counts[r["text"]] = counts.get(r["text"], 0) + 1
        low = min((counts.get(s, 0) for s in pool), default=0)
        return self._rng.choice([s for s in pool if counts.get(s, 0) == low])

    # ---------------------------------------------------------------- reading
    def read(self, feats, truth: str | None = None) -> dict:
        if self.model is None:
            return {"ready": False}
        m = self.model
        lp = m.logprobs(feats)
        hyp = m.decode(lp)
        out = {"ready": True, "version": m.version, "text": hyp, "closest": m.rank(feats, self.candidates(), lp=lp)}
        if truth:
            out["cer"] = round(cer(truth, hyp), 3)
            out["wer"] = round(wer(truth, hyp), 3)
            out["closest_right"] = bool(out["closest"]) and normalize(out["closest"][0]["text"]) == normalize(truth)
        return out

    # ---------------------------------------------------------------- training
    def maybe_train(self):
        s = self.p.summary()
        if s["train"] >= MIN_TO_TRAIN and (self.model is None or s["new_since_training"] >= AUTO_EVERY):
            self.train()

    def train(self) -> bool:
        with self._lock:
            if self.status["state"] == "training":
                return False
            n = sum(r["split"] == "train" for r in self.p.snapshot())
            if n < MIN_TO_TRAIN:
                raise ValueError(f"record at least {MIN_TO_TRAIN} sentences first")
            self.status = {"state": "training", "epoch": 0, "epochs": 0, "started": int(time.time())}
        threading.Thread(target=self._train, daemon=True).start()
        return True

    def _train(self):
        try:
            recs = self.p.snapshot()
            train = [r for r in recs if r["split"] == "train"]
            test = [r for r in recs if r["split"] == "test"]
            dev = [r for r in train if is_dev(r["id"])] if len(train) >= 50 else []
            fit_set = [r for r in train if r not in dev]
            items = lambda rs: [(self.p.features(r["id"]), r["text"]) for r in rs]
            vocab = build_vocab(self.bank + [r["text"] for r in recs])

            def progress(epoch, epochs, score):
                self.status.update(epoch=epoch, epochs=epochs)

            model, info = fit(items(fit_set), items(dev), vocab, progress=progress)
            version = (self.p.metrics[-1]["version"] + 1) if self.p.metrics else 1
            model.version = version
            cands = self.candidates()
            metrics = {
                "version": version, "time": int(time.time()), "n_train": len(train),
                "train_minutes": round(sum(r["frames"] for r in train) / 25 / 60, 1),
                "dev": evaluate(model, items(dev), cands), "test": evaluate(model, items(test), cands), **info,
            }
            self.p.save_model(version, model.to_bytes())
            self.p.add_metrics(metrics)
            self.model = model
            self.status = {"state": "idle", "last": metrics}
            log.info("profile %s: model v%d trained on %d recordings", self.p.id, version, len(train))
        except Exception:
            log.exception("training failed")
            self.status = {"state": "failed"}
            return
        self.maybe_train()  # recordings that arrived during training

    def reevaluate(self):
        """Score the current model on all test recordings (after new tests come in)."""
        if self.model is None:
            return
        test = [r for r in self.p.snapshot() if r["split"] == "test"]
        res = evaluate(self.model, [(self.p.features(r["id"]), r["text"]) for r in test], self.candidates())
        self.p.update_metrics(self.model.version, test=res)
