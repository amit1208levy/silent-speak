"""The deep reader with a tiny encoder made here: no model download, no camera."""

import io
import json
import os
import random
import stat
import zipfile

import cv2
import numpy as np
import pytest
import torch

from silentspeak import deep, phone, sounds
from silentspeak.deep import Clip, DeepReader, Joins, Sample, SoundNet, fit, grown, logprobs, said_at, small, vary
from silentspeak.make_word_model import build
from silentspeak.store import Vault
from silentspeak.wordbeam import Weights, WordModel

WORDS = ["אני", "רוצה", "מים", "לישון", "הולך", "הביתה", "אתה", "קרים"]


def tiny_encoder(seed=0, width=48):
    from espnet.nets.pytorch_backend.transformer.encoder import Encoder

    torch.manual_seed(seed)
    return Encoder(idim=0, attention_dim=width, attention_heads=4, linear_units=2 * width, num_blocks=2, input_layer="conv3d",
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


def person(network):
    return {"kind": deep.KIND, "format": 1, "language": "he", "encoder": deep.ENCODER["sha256"],
            "network": network if isinstance(network, dict) else small(network, tiny_encoder().state_dict(), rank=48),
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
    monkeypatch.setattr(deep, "read_export", lambda path, vowels: [
        Clip(np.zeros((9, 96, 96), np.uint8), "מים", ["majim"], k > 24, f"{path}, second {k}") for k in range(30)])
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


# ---------------------------------------------------------------- the phone's files

def opened(data):
    """A safetensors file's arrays and notes."""
    size = int.from_bytes(data[:8], "little")
    header = json.loads(data[8:8 + size])
    notes, kinds = header.pop("__metadata__"), {v: k for k, v in phone._TYPES.items()}
    arrays = {k: np.frombuffer(data[8 + size:][slice(*h["data_offsets"])], kinds[h["dtype"]]).reshape(h["shape"]) for k, h in header.items()}
    assert 8 + size + sum(a.nbytes for a in arrays.values()) == len(data)
    return arrays, notes


@pytest.fixture(scope="module")
def on_the_phone():
    """An encoder, a person's change to it, and the two files."""
    encoder = tiny_encoder(width=132)                          # over 128: its matrices are kept in 8 bits
    for m in encoder.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            for x, low, high in ((m.weight, 0.7, 1.3), (m.bias, -0.2, 0.2), (m.running_mean, -0.2, 0.2), (m.running_var, 0.5, 1.5)):
                torch.nn.init.uniform_(x, low, high)
    base = {k: v.clone() for k, v in encoder.state_dict().items()}
    net = SoundNet(encoder)
    with torch.no_grad():
        for k, p in net.named_parameters():
            if "frontend" not in k:
                p += 0.02 * torch.randn(p.shape[0], 3) @ torch.randn(3, p.shape[1]) if p.ndim == 2 else 0.05 * torch.randn_like(p)
    them = person(small(net, base, 4))
    encoder.load_state_dict(base)
    public = phone.encoder_file(encoder)
    return base, them, public, phone.person_file(them, "a name", encoder)


def test_the_phones_files_hold_the_whole_network(on_the_phone):
    base, them, public, file = on_the_phone
    (big, public_notes), (own, notes) = opened(public), opened(file)
    assert notes["name"] == "a name" and notes["encoder"] == public_notes["encoder"] == deep.ENCODER["sha256"]
    assert json.loads(notes["sentences"]) == them["sentences"] and json.loads(notes["said"]) == them["said"]
    encoder = tiny_encoder(width=132)
    net = grown(them["network"], encoder)
    want = phone.exact(net, own["check.mouth"])
    assert np.abs(np.exp(want) - np.exp(own["check.reads"])).max() < 0.2          # (the base here has other batch norms)
    # The same network from the two files alone: every number of it comes from them.
    state, used = {k: torch.zeros_like(v) for k, v in net.state_dict().items()}, set()

    def take(arrays, name):
        used.add(name)
        return torch.from_numpy(np.array(arrays[name], np.float32))

    for k in [k.removesuffix(".running_var") for k in state if k.endswith(".running_var")]:
        conv = k.replace(".bn", ".conv").replace("conv_module.norm", "conv_module.depthwise_conv")
        conv = conv.removesuffix(".1") + ".0" if conv.endswith(".1") else conv
        if "frontend3D" in k:
            w, b = take(big, "image.first.weight").permute(0, 3, 1, 2)[:, None], take(big, "image.first.bias")
        elif "trunk" in k:
            layer, block, part = k.split("trunk.layer")[1].split(".")[:3]
            name = f"image.{2 * int(layer) - 2 + int(block)}." + {"bn1": "one", "bn2": "two", "downsample": "side"}[part]
            w, b = take(big, name + ".weight").permute(0, 3, 1, 2), take(big, name + ".bias")
        else:
            name = conv.removeprefix("encoder.")
            w, b = take(own, name + ".weight").permute(0, 2, 1), take(own, name + ".bias")
        state |= {conv + ".weight": w, k + ".weight": torch.ones_like(b), k + ".bias": b, k + ".running_var": torch.ones_like(b) - 1e-5}
        state.pop(conv + ".bias", None) if conv + ".bias" not in net.state_dict() else state.update({conv + ".bias": 0 * b})
    for k, v in net.state_dict().items():
        name = k.removeprefix("encoder.") if k.startswith("encoder.") else "head." + k
        if name + ".up" in own:
            w = take(big, name + ".q") * take(big, name + ".scale")[:, None] + take(own, name + ".up") @ take(own, name + ".down")
            state[k] = w.view(v.shape)
        elif name in own and name not in used:
            state[k] = take(own, name)
    assert used == {*big, *own} - {"check.mouth", "check.reads"}
    net.load_state_dict(state)
    assert np.abs(np.exp(phone.exact(net, own["check.mouth"])) - np.exp(own["check.reads"])).max() < 0.03


def test_the_phones_word_model(words):
    tables = dict(zip(("uni", "ubo", "bk", "bp", "bb", "tk", "tp"), words._tables), words=np.array("\n".join(words.words)))
    data = phone.words_file(tables)
    V, start, end, pairs, triples, names, said = np.frombuffer(data, np.uint32, 7, 4).tolist()
    assert data[:4] == b"SSW1" and (V, start, end, pairs, triples) == (len(words.words), words.start, words.end, len(tables["bk"]), len(tables["tk"]))
    assert len(data) == 32 + 4 * (6 + 2 * V + V + 1 + pairs + pairs + 1 + triples + V + 1 + V + V + 1) + names + said
    for bits in (7, 14):
        x = np.random.default_rng(0).normal(size=500)
        (low, step), which = phone.few(x, bits)
        assert which.max() < 1 << bits and np.abs(low + step * which - x).max() <= 0.51 * step


def test_the_phone_command(taught, tmp_path, monkeypatch):
    monkeypatch.setattr(deep, "ready", lambda say: tiny_encoder())
    torch.save(person(taught[0]), tmp_path / "model.pt")
    deep.main(["phone", str(tmp_path / "me.lips"), "--name", "שם", "--from", str(tmp_path / "model.pt")])
    assert stat.S_IMODE((tmp_path / "me.lips").stat().st_mode) == 0o600
    assert opened((tmp_path / "me.lips").read_bytes())[1]["name"] == "שם"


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
    # Another export with the same recording in it, and a later one.
    later = {**c, "file": "c.npy", "date": "2026-01-02T00:00:00Z"}
    export(tmp_path / "later.zip", [(c, x), (later, x)])
    both = deep.read_exports([tmp_path / "e.zip", tmp_path / "later.zip"])
    assert [k.date[:10] for k in both] == ["2026-01-01", "2026-01-02"]


def test_reads_the_crops_out_of_a_picture(tmp_path):
    """As the app writes them now: sixteen in a row, the last row filled up."""
    y, x = np.mgrid[:96, :96]
    crops = np.stack([np.uint8(120 + 60 * np.sin(x / 9 + k) * np.cos(y / 11 - k)) for k in range(20)])
    tiles = np.concatenate([crops, np.repeat(crops[-1:], 12, 0)])
    sheet = np.concatenate([np.concatenate(list(tiles[r * 16:r * 16 + 16]), 1) for r in range(2)])
    c = {"date": "2026-01-01T00:00:00Z", "file": "a.jpg", "frames": 20, "language": "he", "test": False, "text": "אני רוצה מים"}

    def write(name, c, sheet):
        with zipfile.ZipFile(tmp_path / name, "w") as z:
            z.writestr("recordings/a.jpg", cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
            z.writestr("recordings/clips.json", json.dumps([c]))
        return tmp_path / name

    clip, = deep.read_export(write("e.zip", c, sheet))
    assert clip.crops.shape == crops.shape and np.abs(clip.crops.astype(int) - crops).max() < 12
    for name, wrong, picture in [("few.zip", {**c, "frames": 16}, sheet), ("many.zip", {**c, "frames": 33}, sheet),
                                 ("size.zip", c, sheet[:, :100]), ("colour.zip", c, np.dstack([sheet] * 3))]:
        with pytest.raises(ValueError):
            deep.read_export(write(name, wrong, picture))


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
