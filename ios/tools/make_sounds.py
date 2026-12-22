"""Writes sentences/he_sounds.txt: how each Hebrew word of the dictionary
(he_words.txt) and of the sentence bank (he.txt) sounds, as the sounds the
reading model learns (see Pronouncer.swift).

Hebrew is written without most of its vowels, and lips show sounds, not
spelling: the same letters can be said several ways, and several letters
sound alike. Each word is given its vowels by Phonikud (a Hebrew diacritizer
with marks for the mobile shva; MIT licence), built on Dicta's
dictabert-large-char-menaked (CC BY 4.0), and the vowelled word is turned
into sounds by the rules below. A word of the sentence bank is vowelled in its
sentences (the way it is said there most often wins); every other word alone.

    pip install onnxruntime==1.22.1 tokenizers==0.21.4 phonikud-onnx==1.0.6
    python -I ios/tools/make_sounds.py MODEL.onnx

MODEL.onnx is phonikud-1.0.int8.onnx from huggingface.co/Phonikud/phonikud-onnx
(revision below), checked against its SHA-256. Takes about half an hour.
"""
import collections
import hashlib
import os
import re
import sys
import unicodedata

MODEL_REVISION = "b806189fe1fc0085b1012b7560ffb5e8ecfd72a2"
MODEL_SHA256 = "113afb58d3140502aa1e7691cdc6b240b56cf97e5852fc870e1a7fb5a400dd62"
TOKENIZER = "dicta-il/dictabert-large-char-menaked"
TOKENIZER_REVISION = "4dfc20b94565d7868e1c8c00bf039d38c071a062"

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
WORDS = os.path.join(ROOT, "sentences", "he_words.txt")
BANK = os.path.join(ROOT, "sentences", "he.txt")
OUT = os.path.join(ROOT, "sentences", "he_sounds.txt")

# The sounds, one character each; the same list as Pronouncer.sounds.
SOUNDS = "aeioubvgdhzχtjklmnspfʦrʃʤʧʒw"

HEADER = (
    "# How Hebrew words sound, for the reading model: word, then its sounds\n"
    "# (a e i o u b v g d h z χ t j k l m n s p f ʦ r ʃ ʤ ʧ ʒ w).\n"
    "# Made by ios/tools/make_sounds.py from sentences/he_words.txt and sentences/he.txt.\n"
    "# Vowels by Phonikud (github.com/thewh1teagle/phonikud, MIT licence), built on\n"
    "# dicta-il/dictabert-large-char-menaked (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).\n"
    "# The word list is from hermitdave/FrequencyWords (CC BY-SA 4.0); so is this file.\n"
)

SHVA, VOCAL, DAGESH = "\u05b0", "\u05bd", "\u05bc"
SHIN_DOT, SIN_DOT = "\u05c1", "\u05c2"
VOWELS = {
    "\u05b1": "e", "\u05b2": "a", "\u05b3": "o", "\u05b4": "i", "\u05b5": "e", "\u05b6": "e",
    "\u05b7": "a", "\u05b8": "a", "\u05c7": "o", "\u05b9": "o", "\u05ba": "o", "\u05bb": "u",
}
HARD_SOFT = {"ב": "bv", "כ": "kχ", "ך": "kχ", "פ": "pf", "ף": "pf"}
PLAIN = {
    "ג": "g", "ד": "d", "ז": "z", "ח": "χ", "ט": "t", "ל": "l", "מ": "m", "ם": "m", "נ": "n",
    "ן": "n", "ס": "s", "י": "j", "צ": "ʦ", "ץ": "ʦ", "ק": "k", "ר": "r", "ת": "t", "א": "", "ע": "",
}
WITH_GERESH = {"ג": "ʤ", "ז": "ʒ", "צ": "ʧ", "ץ": "ʧ"}
RUN = re.compile(r"(?:[\u05d0-\u05ea][\u0591-\u05c7\u05f3']*)+")
LETTER = re.compile(r"([\u05d0-\u05ea])([\u0591-\u05c7]*)([\u05f3']?)")
MARKS = re.compile(r"[\u0591-\u05c7]")


def normalize(text):
    """silentspeak.textnorm.normalize (and TextNorm.normalize on the phone)."""
    text = unicodedata.normalize("NFC", text)
    text = MARKS.sub("", text)
    text = re.sub(r"[\u05F3\u05F4'\"]", "", text).lower()
    text = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in text)
    return re.sub(r"\s+", " ", text).strip()


def sounds(word):
    """The sounds of one vowelled word."""
    letters = [(c, set(m), bool(g)) for c, m, g in LETTER.findall(word)]
    out, before = [], ""          # before: the vowel said with the letter before
    for i, (c, marks, geresh) in enumerate(letters):
        last = i == len(letters) - 1
        vowel = next((VOWELS[m] for m in marks if m in VOWELS), "")
        if not vowel and SHVA in marks and VOCAL in marks:
            vowel = "e"
        dagesh = DAGESH in marks
        if c == "ו":
            if vowel == "o" and len([m for m in marks if m in VOWELS]) == 1:
                # Holam male: the o; a vowel before it on the letter before
                # is the diacritizer's slip (שֶׁלֵוֹ is shelo).
                if out and out[-1] and out[-1][-1] in "aeiou":
                    out[-1] = out[-1][:-1]
                s = "o"
            elif dagesh and not vowel:
                s, vowel = ("u" if i == 0 or not before else "vu"), "u"   # shuruk
            elif not vowel and not dagesh and (before in ("o", "u") or letters[i - 1][0] == "ו"):
                s = ""                                          # a written o or u; a doubled vav
            else:
                s = "v" + vowel
            out.append(s)
            before = vowel if s else before
            continue
        if c == "י" and not vowel and not dagesh:
            next_is_last_vav = i + 1 == len(letters) - 1 and letters[i + 1][0] == "ו" and not letters[i + 1][1]
            after_yod = i > 0 and letters[i - 1][0] == "י"
            nxt = letters[i + 1] if i + 1 < len(letters) else None
            before_vowel_vav = nxt is not None and nxt[0] == "ו" and (DAGESH in nxt[1] or "\u05b9" in nxt[1])
            if (before in ("i", "e") or next_is_last_vav or after_yod) and not before_vowel_vav:
                continue                                        # a written i or e; -av; a doubled yod
            out.append("j")
            before = ""
            continue
        if c == "ה":
            if last and not dagesh and not vowel:
                continue                                        # a final silent he
            out.append("ah" if last and vowel == "a" else "h" + vowel)
            before = vowel
            continue
        if c == "ח" and last and vowel == "a":
            out.append("aχ")                                    # a furtive patah
            before = ""
            continue
        if c == "ש":
            cons = "s" if SIN_DOT in marks else "ʃ"
        elif geresh and c in WITH_GERESH:
            cons = WITH_GERESH[c]
        elif c in HARD_SOFT:
            cons = HARD_SOFT[c][0 if dagesh else 1]
        else:
            cons = PLAIN[c]
        out.append(cons + vowel)
        before = vowel
    s = "".join(out)
    assert all(ch in SOUNDS for ch in s), (word, s)
    return s


def vowelled_words(text):
    """(normalised word, sounds) of each Hebrew word of a vowelled text."""
    for run in RUN.findall(text.replace("|", "")):
        key = normalize(run)
        if key and " " not in key:
            s = sounds(run)
            if any(v in s for v in "aeiou"):
                yield key, s


def vowel(model, text):
    """The text with vowels, as Phonikud's add_diacritics, except that a ו it
    would leave bare as a vowel letter, after a letter without a vowel, gets
    the vowel it most likely stands for (o or u), so that its sound is known."""
    import numpy as np
    from phonikud_onnx import model as pm

    sentence = pm.remove_nikkud(text)
    inputs, offsets = model._create_inputs([sentence], "longest")
    outputs = dict(zip(model.output_names, model.session.run(model.output_names, inputs)))
    nikud, shin, extra = outputs["nikud_logits"][0], outputs["shin_logits"][0], outputs["additional_logits"][0]
    classes = pm.NIKUD_CLASSES
    choice = {"ו": [classes.index("\u05b9"), classes.index("\u05bc")]}
    out, prev, said, inside, last = [], 0, False, False, ""   # the letter before: has its own vowel; is one; it
    for i, (a, b) in enumerate(offsets[0]):
        if a > prev:
            out.append(sentence[prev:a])
        if b - a != 1:
            continue
        c, prev = sentence[a:b], b
        if not pm.is_hebrew_letter(c):
            out.append(c)
            said = inside = False
            last = ""
            continue
        k = int(np.argmax(nikud[i]))
        mark = classes[k]
        if mark in ("", pm.MAT_LECT_TOKEN) and c in "אוי":
            # After a letter with its own vowel a bare vowel letter only
            # spells it (בֹּוקֶר); inside a word after one without, a bare ו is
            # the vowel (תַּגִּידוּ, מִדַּעְתּוֹ), but not after a י (חַיָּיו).
            options = choice["ו"] if c == "ו" and inside and not said and last != "י" else None
            mark = "" if options is None else classes[max(options, key=lambda j: nikud[i][j])]
        said, inside, last = any(m in VOWELS for m in mark), True, c
        s = ("\u05c1", "\u05c2")[int(np.argmax(shin[i]))] if c == "ש" else ""
        vocal = VOCAL if extra[i][1] > 0 else ""
        out.append(c + s + mark + vocal)
    out.append(sentence[prev:])
    return "".join(out)


def main(model_path):
    import onnxruntime as ort
    from phonikud_onnx import Phonikud
    from tokenizers import Tokenizer

    with open(model_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != MODEL_SHA256:
        raise SystemExit(f"unexpected model (sha256 {digest})")
    phonikud = Phonikud.from_session(ort.InferenceSession(model_path))
    phonikud.model.tokenizer = Tokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)

    seen = collections.defaultdict(collections.Counter)
    with open(BANK, encoding="utf-8") as f:
        bank = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    for line in bank:
        for key, s in vowelled_words(vowel(phonikud.model, line)):
            seen[key][s] += 1
    result = {k: c.most_common(1)[0][0] for k, c in seen.items()}

    with open(WORDS, encoding="utf-8") as f:
        words = [l.split()[0] for l in f if l.strip() and not l.startswith("#")]
    for n, w in enumerate(words):
        key = normalize(w)
        if key in result or not key or " " in key:
            continue
        found = dict(vowelled_words(vowel(phonikud.model, w)))
        if key in found:
            result[key] = found[key]
        if n % 2000 == 0:
            print(f"{n} of {len(words)}", file=sys.stderr)

    order = {w: i for i, w in enumerate(normalize(w) for w in words)}
    rows = sorted(result.items(), key=lambda kv: (order.get(kv[0], len(order)), kv[0]))
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(HEADER + "".join(f"{k} {s}\n" for k, s in rows))
    print(f"{len(rows)} words -> {os.path.normpath(OUT)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
