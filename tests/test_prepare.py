"""Learning sounds from many people: on a small made-up archive, without a download."""

import io
import tarfile

import cv2
import numpy as np
import torch

from silentspeak import prepare as P
from silentspeak import sounds
from silentspeak.deep import STEPS, SoundNet
from tests.test_deep import tiny_encoder

LEXICON = {"that": "ðæt", "thats": "ðæts", "red": "rɛd", "boy": "bɞ", "go": "gɵ", "now": "nɷ"}     # as make_en_sounds.py writes them


def test_english_words_in_hebrew_sounds():
    assert P.say("That's now, red BOY!", LEXICON) == ["θæʦ", "naw", "ɹed", "boj"]
    assert P.say("that dog", LEXICON) is None and P.say("...", LEXICON) is None
    used = set("".join(P.HEBREW.values()))
    assert used <= set(P.OUTPUTS) and P.OUTPUTS[:len(sounds.OUTPUTS)] == sounds.OUTPUTS
    known = {s for s in sounds.tool("make_en_sounds").INVENTORY}
    assert known <= set(P.HEBREW)                              # every sound the dictionary can give has a name


def movie(path, frames, size=96):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (size, size))
    for k in range(frames):
        w.write(np.full((size, size, 3), 40 + k % 100, np.uint8))
    w.release()
    return path.read_bytes()


def archive(path, clips):
    with tarfile.open(path, "w") as t:
        for i, (speaker, text, frames, video) in enumerate(clips):
            for kind, data in (("label", text.encode()), ("length", str(frames).encode()),
                               ("sample_id", f"{speaker}/v/{i}".encode()), ("video", video)):
                m = tarfile.TarInfo(f"{i:010}.{kind}")
                m.size = len(data)
                t.addfile(m, io.BytesIO(data))


def test_usable_clips_from_every_speaker(tmp_path):
    video = movie(tmp_path / "a.mp4", 60)
    good = "RED BOY GO NOW THAT RED BOY"
    archive(tmp_path / "x.tar", [("id1", good, 60, video), ("id1", good, 60, video), ("id1", good, 60, video),
                                 ("id2", good, 60, video), ("id2", "RED CAT", 60, video),            # an unknown word
                                 ("id3", good, 400, video), ("id3", "GO", 60, video)])               # too long; hardly a word
    found = P.talks(tmp_path / "x.tar", LEXICON)
    assert [t.speaker for t in found] == ["id1", "id1", "id1", "id2"]
    chosen = P.spread(found, hours=100 / 25 / 3600)
    assert [t.speaker for t in chosen] == ["id1", "id2"]
    with open(tmp_path / "x.tar", "rb") as f:
        f.seek(chosen[1].at[0])
        x = P.mouths(f.read(chosen[1].at[1]))
    assert x.shape == (60, 96, 96) and x.dtype == np.uint8 and abs(int(x[10].mean()) - 50) < 6


def test_other_videos_are_refused(tmp_path):
    assert P.mouths(movie(tmp_path / "b.mp4", 20, size=128)) is None
    assert P.mouths(b"not a video") is None


def test_english_outputs_are_dropped():
    net = SoundNet(tiny_encoder(), len(P.OUTPUTS) + 1, width=48).eval()
    hebrew = P.hebrew_only(net)
    n = len(sounds.OUTPUTS) + 1
    x = torch.randn(1, 15, 512)
    with torch.no_grad():
        a, b = net(x, torch.tensor([15])), hebrew(x, torch.tensor([15]))
    assert b.shape == (1, 15 * STEPS, n)
    same = [i for i in range(n) if i not in (sounds.NUMBER["χ"], sounds.NUMBER["r"])]
    d = (a[0, :, same] - b[0, :, same])
    assert torch.allclose(d, d[:, :1].expand_as(d), atol=1e-4)   # the same but for what the other outputs took
