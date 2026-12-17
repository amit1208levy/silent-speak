"""Fast tests that need no camera and no model download:  python -m pytest tests"""

import os
import stat

import numpy as np
import pytest

from silentspeak.coach import Coach, is_test_sentence, load_bank
from silentspeak.personal import PersonalModel, build_vocab, evaluate, fit
from silentspeak.store import Profiles, Vault, pack_crops, unpack
from silentspeak.textnorm import cer, normalize, wer


# ---------------------------------------------------------------- text

def test_normalize_hebrew_strips_niqqud_and_punctuation():
    assert normalize("שָׁלוֹם, עוֹלָם!") == "שלום עולם"
    assert normalize("  Hello,   World. ") == "hello world"
    assert normalize("צה\"ל") == "צהל"


def test_error_rates():
    assert cer("abc", "abc") == 0
    assert cer("abcd", "abed") == 0.25
    assert wer("אני צריך מים", "אני רוצה מים") == pytest.approx(1 / 3)


def test_bank_split_is_stable_and_partial():
    bank = load_bank("he")
    test = [s for s in bank if is_test_sentence(s)]
    assert 0.05 < len(test) / len(bank) < 0.3
    assert test == [s for s in load_bank("he") if is_test_sentence(s)]


# ---------------------------------------------------------------- storage

@pytest.fixture
def vault():
    return Vault(os.urandom(32))


def test_vault_roundtrip_and_tamper(vault):
    blob = vault.seal(b"secret lips", "p/1")
    assert b"secret lips" not in blob
    assert vault.open(blob, "p/1") == b"secret lips"
    with pytest.raises(Exception):
        vault.open(blob, "p/2")  # bound to its file name
    bad = blob[:-1] + bytes([blob[-1] ^ 1])
    with pytest.raises(Exception):
        vault.open(bad, "p/1")
    with pytest.raises(Exception):
        Vault(os.urandom(32)).open(blob, "p/1")  # another key


def test_pack_roundtrip():
    crops = (np.random.default_rng(0).random((12, 96, 96)) * 255).astype(np.uint8)
    feats = np.random.default_rng(1).normal(size=(12, 768)).astype(np.float32)
    c2, f2 = unpack(pack_crops(crops, feats))
    assert c2.shape == crops.shape and np.abs(c2.astype(int) - crops).mean() < 12  # JPEG
    assert np.allclose(f2, feats, atol=1e-2)


def test_profile_recordings_are_encrypted_and_private(tmp_path, vault):
    profiles = Profiles(tmp_path, vault)
    p = profiles.create("עמית", "he")
    crops = np.zeros((10, 96, 96), np.uint8)
    feats = np.ones((10, 768), np.float32)
    rec = p.add_recording("אני צריך מים", "train", crops, feats)
    path = tmp_path / p.id / "rec" / f"{rec['id']}.bin"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / p.id).stat().st_mode) == 0o700
    assert path.read_bytes()[:4] == b"SSV1"
    # a fresh process (new Profiles object) reads it back
    again = Profiles(tmp_path, vault).get(p.id)
    assert again.summary()["train"] == 1
    assert np.allclose(again.load(rec["id"])[1], 1)
    assert again.delete_recording(rec["id"]) and not path.exists()
    with pytest.raises(ValueError):
        again.delete_recording("../../etc/passwd")
    with pytest.raises(KeyError):
        profiles.get("../x")
    profiles.delete(p.id)
    assert not (tmp_path / p.id).exists()


def test_candidates_never_include_test_texts(tmp_path, vault):
    p = Profiles(tmp_path, vault).create("t", "en")
    z = np.zeros((10, 96, 96), np.uint8)
    f = np.zeros((10, 768), np.float32)
    p.add_recording("my own training sentence", "train", z, f)
    p.add_recording("a secret test sentence", "test", z, f)
    c = Coach(p).candidates()
    assert "my own training sentence" in c and "a secret test sentence" not in c


# ---------------------------------------------------------------- training

_PROTO = {ch: np.random.default_rng(42 + i).normal(size=768).astype(np.float32) for i, ch in enumerate("abcd ")}


def _toy(n, rng):
    """Synthetic 'lip features': each letter is a fixed random vector held for 3-5 frames."""
    proto = _PROTO
    words = ["ab", "cd", "abc", "dab", "bad", "cab"]
    items = []
    for _ in range(n):
        text = " ".join(rng.choice(words, size=2))
        frames = [proto[ch] for ch in text for _ in range(rng.integers(3, 6))]
        f = np.stack(frames) + rng.normal(scale=0.3, size=(len(frames), 768)).astype(np.float32)
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        items.append((f.astype(np.float32), text))
    return items


def test_personal_model_learns_and_ranks():
    rng = np.random.default_rng(0)
    train, test = _toy(120, rng), _toy(20, rng)
    vocab = build_vocab(t for _, t in train)
    model, info = fit(train, test[:10], vocab, max_seconds=30)
    res = evaluate(model, test, [t for _, t in train + test])
    assert res["cer"] < 0.2, res
    assert res["sentence_acc"] > 0.7, res
    m2 = PersonalModel.from_bytes(model.to_bytes())
    assert m2.read(test[0][0]) == model.read(test[0][0])
