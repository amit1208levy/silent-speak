"""How Hebrew text sounds: the same sounds, dictionary and rules as the app's
Pronouncer.swift. Lips show sounds, not spelling, so the deep reader learns
sounds and a word model turns them back into words.

With the optional vowelizer (`pip install phonikud-onnx onnxruntime`) a text's
words get the vowels they have in their sentence, which a dictionary cannot
know (המוכר is hamoχer, the seller, not hamukar, the known): better labels to
learn from. Without it, or for a single word, the dictionary is used.
"""

from __future__ import annotations

import importlib.util
import logging
from functools import lru_cache
from pathlib import Path

from .textnorm import normalize

log = logging.getLogger("silentspeak")

ROOT = Path(__file__).resolve().parent.parent
SOUNDS = "aeioubvgdhzχtjklmnspfʦrʃʤʧʒw"
OUTPUTS = [" ", *SOUNDS]                                   # what the model writes; output 0 is the CTC blank
NUMBER = {s: i + 1 for i, s in enumerate(OUTPUTS)}

_PREFIX = {"ו": "ve", "ה": "ha", "ב": "be", "ל": "le", "מ": "mi", "ש": "ʃe", "כ": "ke"}
_PLAIN = {
    "ג": "g", "ד": "d", "ז": "z", "ח": "χ", "ט": "t", "ל": "l", "מ": "m", "ם": "m", "נ": "n", "ן": "n",
    "ס": "s", "צ": "ʦ", "ץ": "ʦ", "ק": "k", "ר": "r", "ש": "ʃ", "ת": "t", "ך": "χ", "ף": "f",
}


@lru_cache(maxsize=1)
def dictionary() -> dict[str, str]:
    """sentences/he_sounds.txt: word -> its sounds."""
    out = {}
    for line in (ROOT / "sentences" / "he_sounds.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and not line.startswith("#"):
            out[parts[0]] = parts[1]
    return out


def word(w: str) -> str:
    """The sounds of one normalised word: from the dictionary, else as a prefix
    (ו, ה, ב, ל…) and a word of it, else guessed from its letters."""
    known = dictionary()
    if w in known:
        return known[w]
    for k in range(1, 4):
        if len(w) - k < 2 or w[k - 1] not in _PREFIX:
            break
        if w[k:] in known:
            return "".join(_PREFIX[c] for c in w[:k]) + known[w[k:]]
    return guess(w)


def guess(w: str) -> str:
    """ו and י as vowels between letters, an a between two consonants, א and ע
    silent but at the start."""
    out, after_consonant = [], False

    def consonant(s):
        nonlocal after_consonant
        out.append(("a" if after_consonant else "") + s)
        after_consonant = True

    def vowel(s):
        nonlocal after_consonant
        out.append(s)
        after_consonant = False

    for i, c in enumerate(w):
        first, last = i == 0, i == len(w) - 1
        if c in "אע":
            if first:
                vowel("a")
        elif c in "בכפ":
            consonant({"ב": "bv", "כ": "kχ", "פ": "pf"}[c][0 if first else 1])
        elif c == "ה":
            if not last:
                consonant("h")
            elif after_consonant:
                vowel("a")
        elif c in "וי":
            if first or w[i - 1] == c:
                consonant("v" if c == "ו" else "j")
            elif last or w[i + 1] != c:
                vowel("o" if c == "ו" else "i")
        elif c in _PLAIN:
            consonant(_PLAIN[c])
    return "".join(out)


def tool(name: str):
    """A script of ios/tools as a module: the app's build and this reader share them."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "ios" / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Vowelizer:
    """Vowels in context, by Phonikud (as ios/tools/make_sounds.py uses it to
    make the dictionary)."""

    def __init__(self):
        self._rules = tool("make_sounds")
        import hashlib

        import onnxruntime
        from huggingface_hub import hf_hub_download
        from phonikud_onnx import Phonikud
        from tokenizers import Tokenizer

        path = hf_hub_download("Phonikud/phonikud-onnx", "phonikud-1.0.int8.onnx", revision=self._rules.MODEL_REVISION)
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != self._rules.MODEL_SHA256:
            raise ValueError("unexpected vowelizer model")
        self._model = Phonikud.from_session(onnxruntime.InferenceSession(path)).model
        self._model.tokenizer = Tokenizer.from_pretrained(self._rules.TOKENIZER, revision=self._rules.TOKENIZER_REVISION)

    def __call__(self, text: str) -> list[str] | None:
        """The sounds of each word of a normalised text, or None when its
        words cannot be told apart in the vowelled text."""
        try:
            runs = self._rules.RUN.findall(self._rules.vowel(self._model, text).replace("|", ""))
            if [normalize(r) for r in runs] == text.split():
                return [self._rules.sounds(r) for r in runs]
        except (AssertionError, ValueError, IndexError):
            pass
        return None


def vowelizer() -> Vowelizer | None:
    """The vowelizer, or None when it is not installed."""
    try:
        return Vowelizer()
    except ImportError:
        log.warning("phonikud-onnx is not installed: the words' sounds come from the dictionary")
        return None


def of_text(text: str, vowels: Vowelizer | None = None) -> list[str]:
    """The sounds of each word of a text."""
    text = normalize(text)
    in_context = vowels(text) if vowels else None
    if in_context and all(in_context):
        return in_context
    return [word(w) for w in text.split()]


def encode(sounds: list[str]) -> list[int]:
    """Words' sounds -> model outputs, with a space between words."""
    return [NUMBER[s] for s in " ".join(s for s in sounds if s)]
