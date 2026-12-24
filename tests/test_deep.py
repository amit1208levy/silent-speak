"""The deep reader with a tiny encoder made here: no model download, no camera."""

import io
import json
import os
import random
import stat
import zipfile

import numpy as np
import pytest
import torch

from silentspeak import deep, sounds
from silentspeak.deep import Clip, DeepReader, Joins, Sample, SoundNet, fit, grown, logprobs, said_at, small, vary
from silentspeak.make_word_model import build
from silentspeak.store import Vault
from silentspeak.wordbeam import Weights, WordModel

WORDS = ["אני", "רוצה", "מים", "לישון", "הולך", "הביתה", "אתה", "קרים"]


def tiny_encoder(seed=0):
    from espnet.nets.pytorch_backend.transformer.encoder import Encoder

    torch.manual_seed(seed)
    return Encoder(idim=0, attention_dim=48, attention_heads=4, linear_units=96, num_blocks=2, input_layer="conv3d",
                   dropout_rate=0.0, positional_dropout_rate=0.0, macaron_style=True, encoder_attn_layer_type="rel_mha",
                   use_cnn_module=True, cnn_module_kernel=7, relu_type="swish").eval()


LOOKS = np.random.default_rng(5).normal(size=(len(sounds.OUTPUTS) + 1, deep.SEEN)).astype(np.float32)


def lips(words, rng, held=(2, 4), noise=0.4):
    """Made-up image-layer outputs: every sound looks like itself for a few frames."""
    y = sounds.encode([sounds.word(w) for w in words])
    x = np.stack([LOOKS[s] for s in y for _ in range(rng.integers(*held))])
    return torch.from_numpy(x + rng.normal(scale=noise, size=x.shape).astype(np.float32)), y


def samples(n, rng):
    out = []
    for _ in range(n):
        words = rng.choice(WORDS, size=rng.integers(3, 6))
        seen = [lips(words, rng)[0] for _ in range(4)]
        out.append(Sample(seen, lips(words, rng)[1]))
    return out


@pytest.fixture(scope="module")
def taught():
    """A tiny network that learned the made-up lips."""
    net = SoundNet(tiny_encoder())
    losses = []
    fit(net, samples(60, np.random.default_rng(0)), 16, 3e-3, 1e-2, joined=0.5, join_from=8, batch=160,
        progress=lambda e, n, loss: losses.append(loss))
    return net, losses


# ---------------------------------------------------------------- training

def test_a_network_learns_sounds(taught):
    net, losses = taught
    assert losses[-1] < 0.3 * losses[0]
    x, y = lips(["אתה", "הולך", "לישון"], np.random.default_rng(9))
    best = logprobs(net, x).argmax(1)
    assert [s for s, before in zip(best, [0, *best]) if s and s != before] == [s for s, b in zip(y, [0, *y]) if s != b]


def test_the_image_layers_are_never_trained(taught):
    before, after = tiny_encoder().state_dict(), taught[0].encoder.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before if k.startswith("frontend."))
    assert not torch.equal(before["encoders.0.self_attn.linear_q.weight"], after["encoders.0.self_attn.linear_q.weight"])
    assert all(torch.equal(before[k], after[k]) for k in before if "running" in k or "num_batches" in k)


def test_when_each_sound_was_said():
    y = [3, 3, 1, 5]                                             # the same sound twice needs a blank between
    path = [0, 3, 3, 0, 3, 1, 1, 5, 0, 0]
    lp = np.full((len(path), 7), -9.0)
    lp[np.arange(len(path)), path] = -0.01
    assert said_at(lp, y) == pytest.approx([0.2, 0.45, 0.6, 0.75])
    assert said_at(lp[:4], y) is None                            # too short for it
    y = [2 + k % 9 for k in range(150)]                          # a long clip: over two hundred states to go through
    lp = np.full((300, 12), -9.0)
    lp[np.arange(300), np.repeat(y, 2)] = -0.01
    assert said_at(lp, y) == pytest.approx([(2 * k + 1) / 300 for k in range(150)])


def test_joined_sentences_look_like_what_they_say():
    """Every made-up frame shows the number of its sound, so a joined clip must spell its own label."""
    rng, clips, when = random.Random(3), [], []
    for i in range(12):
        words = [WORDS[(i + k) % len(WORDS)] for k in range(4)]
        y = sounds.encode([sounds.word(w) for w in words])
        clips.append(Sample([torch.tensor([[float(s)] for s in y for _ in range(k)]) for k in (4, 4, 6, 8)], y))
        when.append([(q + 0.5) / len(y) for q in range(len(y))])
    joins, space = Joins(clips, when), sounds.NUMBER[" "]
    once = lambda s: [a for a, b in zip(s, [None, *s]) if a != b]
    texts = set()
    for _ in range(200):
        x, y = joins.make(rng)
        shown = once(x[:, 0].int().tolist())
        shown = shown[1:] if shown[0] == space else shown        # half a pause may be left at the ends
        assert (shown[:-1] if shown[-1] == space else shown) == once(y)
        texts.add(tuple(y))
    assert len(texts) > 150 and not texts <= {tuple(c.target) for c in clips}


def test_variations_keep_the_shape_and_differ():
    crops = (np.random.default_rng(0).random((30, 96, 96)) * 255).astype(np.uint8)
    seen = [vary(crops, random.Random(s)) for s in range(8)]
    assert all(x.shape[1:] == (96, 96) and 24 <= len(x) <= 38 and x.min() >= 0 and x.max() <= 255 for x in seen)
    assert len({len(x) for x in seen}) > 1
    assert np.array_equal(vary(crops, random.Random(1)), vary(crops, random.Random(1)))


# ---------------------------------------------------------------- the model file

@pytest.fixture(scope="module")
def words():
    text = ["אני רוצה מים", "אני הולך הביתה", "אתה רוצה לישון", "אתה הולך לישון", "אני רוצה מים קרים"] * 20
    return WordModel(build(text, min_count=2, keep2=1, keep3=1))


def person(net, rank=48):
    return {"kind": deep.KIND, "format": 1, "language": "he",
            "encoder": deep.ENCODER["sha256"], "network": small(net, tiny_encoder().state_dict(), rank),
            "said": {"מים": {"majim": 2}}, "sentences": ["אני רוצה מים"], "about": {}}


def test_a_small_file_reads_the_same(taught):
    net = taught[0]
    again = grown(small(net, tiny_encoder().state_dict(), rank=48), tiny_encoder())
    x = lips(["אני", "רוצה", "מים"], np.random.default_rng(2))[0]
    assert np.abs(logprobs(net, x) - logprobs(again, x)).mean() < 0.05


def test_the_file_is_encrypted_and_checked(taught, tmp_path):
    vault, path = Vault(os.urandom(32)), tmp_path / "deep" / "he.bin"
    deep.save(person(taught[0]), vault, path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert "מים".encode() not in path.read_bytes()
    assert deep.load(vault, path)["said"] == {"מים": {"majim": 2}}
    with pytest.raises(Exception):
        deep.load(Vault(os.urandom(32)), path)
    for bad in ({}, {"kind": "other"}, {**person(taught[0]), "format": 2}, {**person(taught[0]), "network": {}}, {**person(taught[0]), "encoder": "another"}):
        with pytest.raises(ValueError):
            deep.save(bad, vault, path)


def test_a_model_moves_to_another_computer(taught, tmp_path, monkeypatch):
    """train --to there, install here."""
    monkeypatch.setenv("SILENTSPEAK_KEY_FILE", str(tmp_path / "key"))
    monkeypatch.setattr(deep, "MODEL", tmp_path / "deep" / "he.bin")
    asked = []
    monkeypatch.setattr(deep, "ready", asked.append)
    monkeypatch.setattr(deep, "read_export", lambda path, vowels: [Clip(np.zeros((9, 96, 96), np.uint8), "מים", ["majim"], k > 24) for k in range(30)])
    monkeypatch.setattr(sounds, "vowelizer", lambda: None)
    monkeypatch.setattr(deep, "train", lambda clips, encoder, **_: {**person(taught[0]), "about": {"clips": len(clips), "minutes": 1.0}})
    deep.main(["train", "export.zip", "--to", str(tmp_path / "model.pt")])
    assert stat.S_IMODE((tmp_path / "model.pt").stat().st_mode) == 0o600 and not (tmp_path / "deep").exists()
    deep.main(["install", str(tmp_path / "model.pt")])
    assert deep.load(Vault((tmp_path / "key").read_bytes()))["about"]["clips"] == 25          # the five test clips were left out
    asked.clear()
    torch.save({"kind": "other"}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        deep.main(["install", str(tmp_path / "bad.pt")])
    assert not asked                                           # refused before anything is downloaded


# ---------------------------------------------------------------- reading

@pytest.fixture(scope="module")
def reader(taught, words):
    return DeepReader(person(taught[0]), words, tiny_encoder(), weights=Weights(language=0.5, word=0.5))


def test_reads_sentences(reader):
    rng = np.random.default_rng(4)
    for text in ("אני רוצה מים", "אתה הולך הביתה", "אני רוצה לישון"):
        lp = logprobs(reader.net, lips(text.split(), rng)[0])
        assert reader.sentences(lp)[0] == text
        near = reader.closest(lp, ["אני הולך הביתה", text, "אתה רוצה מים קרים"], top=2)
        assert near[0] == {"text": text, "sure": True} and len(near) == 2
        assert reader.closest(lp, [text + "!", text], top=2) == [{"text": text + "!", "sure": True}]       # the same words
        other = reader.closest(lp, ["אתה רוצה מים קרים", "מים"], top=1)          # what was said is not on this list
        assert not other[0]["sure"]
    assert reader.closest(lp, []) == []


def test_the_judge_can_change_the_choice(reader, monkeypatch):
    lp = logprobs(reader.net, lips(["אני", "רוצה", "מים"], np.random.default_rng(4))[0])
    others = reader.sentences(lp, top=3)
    monkeypatch.setattr(reader, "judge", lambda texts, whole: [0.0 if others[1].startswith(t) else -1000.0 for t in texts])
    assert reader.sentences(lp)[0] == others[1]


def test_whole_way_from_frames(reader):
    crops = (np.random.default_rng(0).random((20, 96, 96)) * 255).astype(np.uint8)
    assert reader.logprobs(crops).shape == (20 * deep.STEPS, len(sounds.OUTPUTS) + 1)
    found = reader.read(crops)
    assert isinstance(found["text"], list) and all(set(k) == {"text", "sure"} for k in found["known"])
    r = deep.test(reader, [Clip(crops, "אני רוצה מים", ["ani", "roʦe", "majim"], True)])
    assert r["clips"] == 1 and 0 <= r["letters"] and 0 <= r["words"] and r["picked"] in (0, 1) and r["known"] > 100


# ---------------------------------------------------------------- the export

def export(path, clips):
    with zipfile.ZipFile(path, "w") as z:
        for c, x in clips:
            b = io.BytesIO()
            np.save(b, x)
            z.writestr("recordings/" + c["file"], b.getvalue())
        z.writestr("recordings/clips.json", json.dumps([c for c, _ in clips], ensure_ascii=False))


def test_reads_an_export(tmp_path):
    x = np.zeros((60, 96, 96), np.uint8)
    c = {"date": "2026-01-01T00:00:00Z", "file": "a.npy", "frames": 60, "language": "he", "test": False, "text": "אני רוצה מים"}
    short = {**c, "file": "b.npy", "frames": 4, "text": "אני רוצה מים קרים בבקשה"}     # more sounds than the clip has room for
    export(tmp_path / "e.zip", [(c, x), (short, x[:4])])
    clips = deep.read_export(tmp_path / "e.zip")
    assert len(clips) == 1 and clips[0].words == ["אני", "רוצה", "מים"] and len(clips[0].sounds) == 3 and not clips[0].test
    export(tmp_path / "bad.zip", [({**c, "file": "a.npy", "frames": 61}, x)])
    with pytest.raises(ValueError):
        deep.read_export(tmp_path / "bad.zip")


# ---------------------------------------------------------------- the language model

def test_the_judge_reads_a_tree_of_beginnings_as_it_would_line_by_line():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen3Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, head_dim=8)
    judge = deep.Judge.__new__(deep.Judge)
    judge.model, judge.before, judge.after, judge.known = transformers.Qwen3ForCausalLM(config).eval(), [7], [9], {}
    judge._split = lambda text: [10 + ord(c) - ord("a") for c in text]
    judge._forget()

    def alone(ids):
        with torch.no_grad():
            lp = judge.model(torch.tensor([ids])).logits[0].log_softmax(-1)
        return sum(float(lp[k - 1, ids[k]]) for k in range(1, len(ids)))

    rng = random.Random(0)
    texts = ["ab", "abc", "b"]
    for whole in (False, False, True):                         # each time longer beginnings of the same sentences
        got = judge(texts, whole)
        want = [alone([7, *judge._split(t), *([9] if whole else [])]) for t in texts]
        assert got == pytest.approx(want, abs=1e-3)
        texts = [rng.choice(texts) + "".join(rng.choice("abcd") for _ in range(rng.randint(1, 4))) for _ in range(12)]
    assert len(judge._parent) < 1 + sum(map(len, texts)) * 3 and len(judge.known) > 20
    judge._forget()
    assert judge(["abca"], False) == pytest.approx([alone([7, 10, 11, 12, 10])], abs=1e-3)
