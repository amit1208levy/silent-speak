"""Sounds, the word model and the beam search between them: no model download, no camera."""

import gzip
import hashlib
import io
import math

import numpy as np
import pytest

from silentspeak import make_word_model, sounds
from silentspeak.make_word_model import build, download, sentences
from silentspeak.wordbeam import Lexicon, OwnWords, Weights, WordModel, pronunciations, read, word_logp

TEXT = ["אני רוצה מים", "אני רוצה לישון", "אתה רוצה מים", "אני הולך הביתה", "אתה הולך לישון", "היא רוצה מים קרים"] * 30


@pytest.fixture(scope="module")
def words():
    return WordModel(build(TEXT, extra=["קפה"], min_count=5, keep2=1, keep3=1))


# ---------------------------------------------------------------- sounds

def test_words_are_said_by_the_dictionary_a_prefix_or_a_guess():
    known = sounds.dictionary()
    w = next(w for w in known if "ו" + w not in known and w[0] != "ו")
    assert sounds.word(w) == known[w]
    assert sounds.word("ו" + w) == "ve" + known[w]
    assert "זגרלון" not in known and sounds.word("זגרלון") == "zagaralon"
    assert set("".join(known.values())) <= set(sounds.SOUNDS)


def test_the_app_says_words_the_same_way(monkeypatch):
    """The examples of the app's PronouncerTests."""
    small = {"ספר": "sefer", "שלום": "ʃalom", "בית": "bajit", "מה": "ma", "מי": "mi", "שמח": "sameaχ"}
    monkeypatch.setattr(sounds, "dictionary", lambda: small)
    assert sounds.of_text("שָׁלוֹם, מה?") == ["ʃalom", "ma"]
    for w, said in {"ובבית": "vebebajit", "השמח": "hasameaχ", "גדול": "gadol", "אני": "ani", "ילדה": "jalada"}.items():
        assert sounds.word(w) == said


def test_a_text_is_written_as_model_outputs():
    said = sounds.of_text("מים, מים!")
    assert said == [sounds.word("מים")] * 2
    out = sounds.encode(said)
    assert out.count(sounds.NUMBER[" "]) == 1 and 0 not in out          # 0 is the CTC blank
    assert "".join(sounds.OUTPUTS[i - 1] for i in out) == " ".join(said)


# ---------------------------------------------------------------- word model

def test_word_model_probabilities_add_up(words):
    size = len(words.words)
    n = words.number
    for a, b in [(-1, n["<s>"]), (n["<s>"], n["אני"]), (n["אני"], n["רוצה"]), (n["מים"], n["קפה"])]:
        p = [math.exp(word_logp(w, a, b, *words.tables)) for w in range(size)]
        assert sum(p) == pytest.approx(1, abs=1e-3)
    after = lambda a, b, w: word_logp(n[w], n[a], n[b], *words.tables)
    assert after("אני", "רוצה", "מים") > after("אני", "רוצה", "הביתה")


def test_corpus_lines_become_plain_sentences():
    lines = "שלום לך, מה שלומך?\nHello there\nאני רוצה \"מים\". בוא הנה\nאחת\n"
    packed = gzip.compress(lines.encode())
    chunks = [packed[i:i + 7] for i in range(0, len(packed), 7)]
    assert list(sentences(chunks)) == ["שלום לך מה שלומך", "אני רוצה מים", "בוא הנה"]


def test_only_the_expected_corpus_is_used(monkeypatch):
    monkeypatch.setattr(make_word_model.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"abcdef"))
    assert b"".join(download(take=4, sha256=hashlib.sha256(b"abcd").hexdigest())) == b"abcd"
    with pytest.raises(ValueError):
        list(download(take=4))


# ---------------------------------------------------------------- reading

def shown(text, rng, noise=0.0, blur=1.0):
    """Log-probabilities as a model would give them for a text: each sound for two frames, then a blank."""
    rows = []
    for i in sounds.encode(sounds.of_text(text)):
        for k in (i, i, 0):
            r = np.zeros(len(sounds.OUTPUTS) + 1)
            r[k] = 6 * blur
            rows.append(r)
    x = np.array(rows) + rng.normal(scale=noise, size=(len(rows), len(sounds.OUTPUTS) + 1))
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def lexicon(words):
    said = {w: {sounds.word(w): 1} for w in words.words if w[0] != "<"}
    return Lexicon(pronunciations(said, words, sounds.NUMBER), len(sounds.OUTPUTS) + 1, words.unigram)


def test_clear_lips_are_read_word_for_word(words, lexicon):
    rng = np.random.default_rng(0)
    for text in ("אני רוצה מים", "היא רוצה מים קרים", "אתה הולך הביתה"):
        best = read(shown(text, rng), lexicon, words, width=50, top=3)
        assert best[0].text == text
        assert all(a.score >= b.score for a, b in zip(best, best[1:])) and len({r.text for r in best}) == len(best)


def test_the_language_decides_when_the_lips_do_not(words, lexicon):
    rng = np.random.default_rng(1)
    hits = {}
    for language in (0.0, 1.0):
        w = Weights(language=language, word=0.0)
        hits[language] = sum(read(shown("אני רוצה לישון", rng, noise=3.2), lexicon, words, w, width=100)[0].text == "אני רוצה לישון"
                             for _ in range(30))
    assert hits[1.0] > hits[0.0]


def test_own_sentences_are_expected_more(words, lexicon):
    lp = shown("אתה רוצה קפה", np.random.default_rng(2), blur=0.45)
    own = OwnWords(["אתה רוצה קפה"] * 5, words)
    plain = read(lp, lexicon, words, Weights(language=2.0), width=100, top=20)
    mine = read(lp, lexicon, words, Weights(language=2.0, own=0.5), own, width=100, top=20)
    margin = lambda rs: next(r.score for r in rs if r.text == "אתה רוצה קפה") - max(r.score for r in rs if r.text != "אתה רוצה קפה")
    assert margin(mine) > margin(plain)


def test_nothing_is_read_from_nothing(words, lexicon):
    assert read(np.zeros((0, 30)), lexicon, words) == []
    assert read(np.full((5, 30), np.nan), lexicon, words) == []
    silence = np.full((10, len(sounds.OUTPUTS) + 1), -20.0)
    silence[:, 0] = 0
    assert read(silence, lexicon, words) == [] or len(read(silence, lexicon, words)[0].text.split()) <= 1
