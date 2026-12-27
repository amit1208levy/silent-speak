"""Measuring on another day, with a reader and a training made up here."""

import numpy as np
import pytest

from silentspeak import deep, measure, sounds
from silentspeak.deep import Clip


def clip(text, date, test=False, frames=40):
    crops = np.zeros((frames, 96, 96), np.uint8)
    crops[0, 0, 0] = len(text)
    return Clip(crops, text, [sounds.word(w) for w in text.split()], test, date)


CLIPS = [clip("אני רוצה מים", "2027-01-01T10:00:00Z"), clip("אתה הולך", "2027-01-01T10:01:00Z", test=True),
         clip("הולך הביתה", "2027-01-02T10:00:00Z"), clip("אני רוצה לישון", "2027-01-04T10:00:00Z"),
         clip("אתה הולך", "2027-01-05T10:00:00Z", test=True), clip("אני רוצה מים", "2027-01-05T10:01:00Z")]


class Reader:
    """Writes a clip's sounds, all but the first; hears freely, and picks, what it is told to."""

    known = ["הולך הביתה"]

    def __init__(self, free, pick):
        self.free, self.pick = free, pick

    def logprobs(self, crops):
        said = next(c for c in CLIPS if c.crops is crops)
        steps = [s for y in sounds.encode(said.sounds)[1:] for s in (y, y, 0)]
        self.text = said.text
        return np.log(np.eye(len(sounds.OUTPUTS) + 1)[steps] + 1e-6)

    def sentences(self, lp, top):
        return [self.free[self.text]] if self.text in self.free else []

    def closest(self, lp, texts, top):
        assert self.text in texts and "הולך הביתה" in texts
        return [{"text": self.pick.get(self.text, self.text), "sure": True}]


def test_never_learns_from_what_it_reads_or_from_test_sentences():
    learn, read = measure.divided(CLIPS, "2027-01-05")
    assert [c.date[:10] for c in learn] == ["2027-01-01", "2027-01-02", "2027-01-04"] and read == CLIPS[4:]
    assert not any(c.test for c in learn)
    learn, same = measure.divided(CLIPS, "2027-01-05", "2027-01-02T10")
    assert learn == CLIPS[:1] and same == read
    assert measure.divided(CLIPS, "2027-01-02", "2028-01-01")[0] == CLIPS[:1]          # not even when asked to


def test_writes_each_sound_once():
    lp = np.log(np.eye(5)[[0, 3, 3, 0, 3, 1, 1, 0]] + 1e-6)
    assert measure.written(lp) == [3, 3, 1]


def test_counts_what_is_wrong():
    read = CLIPS[4:]
    r = measure.measure(Reader({"אתה הולך": "אתה הביתה"}, {"אני רוצה מים": "הולך הביתה"}), read, ["אני רוצה מים", "הולך הביתה"])
    sounds_ = sum(len(sounds.encode(c.sounds)) for c in read)
    assert r["sounds"] == pytest.approx(len(read) / sounds_)                            # the first sound of each
    assert (r["clips"], r["new"], r["picked"], r["known"]) == (2, 1, 1, 3)
    assert r["words"] == 0.5                                                           # only of the sentence it did not learn
    assert "words" not in measure.measure(Reader({}, {}), read, [c.text for c in read])


@pytest.fixture
def made_up(monkeypatch):
    """No download and no training: main() with the reader above."""
    asked = {}

    def train(clips, encoder, *, device, progress):
        asked.update(clips=clips, device=device)
        return {"kind": deep.KIND, "format": 1, "encoder": deep.ENCODER["sha256"], "network": {"a": 1},
                "sentences": [c.text for c in clips]}

    monkeypatch.setattr(deep, "read_exports", lambda paths, vowels: CLIPS[:1] * 20 + CLIPS[1:])
    monkeypatch.setattr(deep, "ready", lambda say: "an encoder")
    monkeypatch.setattr(deep, "published_encoder", lambda: "another encoder")
    monkeypatch.setattr(deep.WordModel, "load", lambda path: None)
    monkeypatch.setattr(deep, "train", train)
    monkeypatch.setattr(deep, "DeepReader", lambda person, words, encoder, device: asked.update(encoder=encoder) or Reader({}, {}))
    return asked


def test_the_command_tells_totals_and_no_sentence(made_up, capsys, tmp_path):
    measure.main(["A.zip", "--read", "2027-01-05", "--before", "2027-01-02T10", "--device", "mps", "--to", str(tmp_path / "m.pt")])
    out = capsys.readouterr().out
    assert len(made_up["clips"]) == 20 and made_up["device"] == "mps" and made_up["encoder"] == "another encoder"
    assert "sounds wrong" in out and "2 of 2 right" in out and "100% of the words wrong" in out
    assert not any(w in out for c in CLIPS for w in c.text.split())
    made_up.clear()
    measure.main(["A.zip", "--read", "2027-01-05", "--model", str(tmp_path / "m.pt")])
    assert "clips" not in made_up and "2 of 2 right" in capsys.readouterr().out         # read with the file, trained nothing


@pytest.mark.parametrize("days", [["--read", "yesterday"], ["--read", "20270105"], ["--read", "2027-01-05T10:00+02:00"], ["--read", "2027-02-01"], ["--read", "2027-01-01"]])
def test_refuses_days_with_nothing_to_measure(made_up, days):
    with pytest.raises(SystemExit) as why:
        measure.main(["A.zip", *days])
    assert why.value.code not in (0, None)
