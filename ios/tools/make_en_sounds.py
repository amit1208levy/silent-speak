"""Writes sentences/en_sounds.txt: how English words sound, for the English
reading model (LipKit/.../Pronouncer.swift, English). Every word of
sentences/en_words.txt and of the English sentence bank (sentences/en.txt)
that the CMU Pronouncing Dictionary has, with its sounds: the dictionary's
ARPAbet phonemes, stress left out (but an unstressed AH, the schwa, kept
apart), one character each. The dictionary is pinned to one commit and
checked against its SHA-256; its licence (BSD) goes in the file's header.

    python -I ios/tools/make_en_sounds.py
"""
import hashlib
import os
import re
import urllib.request

COMMIT = "74790861f652b15e4ac49015a90074ad62a27690"
BASE = f"https://raw.githubusercontent.com/cmusphinx/cmudict/{COMMIT}"
SHA256 = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
HERE = os.path.dirname(__file__)
SENTENCES = os.path.join(HERE, "..", "..", "sentences")
OUT = os.path.join(SENTENCES, "en_sounds.txt")

# ARPAbet to one character each; the same list as Pronouncer.englishSounds.
# Diphthongs get a character of their own (the app shows them as two).
PHONES = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AH0": "ə", "AO": "ɔ", "AW": "ɷ", "AY": "ɐ", "EH": "ɛ", "ER": "ɝ",
    "EY": "ɘ", "IH": "ɪ", "IY": "i", "OW": "ɵ", "OY": "ɞ", "UH": "ʊ", "UW": "u",
    "B": "b", "CH": "ʧ", "D": "d", "DH": "ð", "F": "f", "G": "g", "HH": "h", "JH": "ʤ", "K": "k",
    "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "r", "S": "s", "SH": "ʃ", "T": "t",
    "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}
INVENTORY = "ɑæʌəɔɷɐɛɝɘɪiɵɞʊubʧdðfghʤklmnŋprsʃtθvwjzʒ"


def normalize(text: str) -> str:
    """As TextNorm.normalize, for Latin text: lower case, apostrophes and
    quotes dropped, anything else that is not a letter or digit a space."""
    text = text.lower().replace("'", "").replace('"', "")
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def sounds(phones: list) -> str:
    out = []
    for p in phones:
        key = p if p == "AH0" else re.sub(r"\d", "", p)
        out.append(PHONES[key])
    return "".join(out)


def dictionary() -> dict:
    data = urllib.request.urlopen(f"{BASE}/cmudict.dict", timeout=60).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"unexpected contents (sha256 {digest})")
    plain, joined = {}, {}
    for line in data.decode("utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        word, *phones = line.split()
        if "(" in word:                     # a second way to say it: the first is kept
            continue
        key = normalize(word)
        if not re.fullmatch("[a-z]+", key):
            continue
        # "were" and "we're" are both "were" once written without the
        # apostrophe: the word without one wins.
        target = joined if "'" in word else plain
        target.setdefault(key, sounds(phones))
    return {**joined, **plain}


def words() -> list:
    seen, out = set(), []
    with open(os.path.join(SENTENCES, "en_words.txt"), encoding="utf-8") as f:
        rows = [line.split()[0] for line in f if line.strip() and not line.startswith("#")]
    with open(os.path.join(SENTENCES, "en.txt"), encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                rows += normalize(line).split()
    for w in rows:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def main() -> None:
    lexicon = dictionary()
    licence = urllib.request.urlopen(f"{BASE}/LICENSE", timeout=60).read().decode("utf-8")
    rows, missing = [], 0
    for w in words():
        s = lexicon.get(w)
        if s is None:
            missing += 1
            continue
        assert all(c in INVENTORY for c in s), (w, s)
        rows.append(f"{w} {s}")
    header = (
        "# How English words sound, for the reading model: word, then its sounds\n"
        f"# ({' '.join(INVENTORY)}).\n"
        "# Made by ios/tools/make_en_sounds.py from sentences/en_words.txt and sentences/en.txt,\n"
        f"# with the CMU Pronouncing Dictionary (github.com/cmusphinx/cmudict, commit {COMMIT[:12]}),\n"
        "# whose licence follows.\n#\n"
        + "".join(f"# {line}".rstrip() + "\n" for line in licence.splitlines())
    )
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(rows) + "\n")
    print(f"{len(rows)} words ({missing} not in the dictionary) -> {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
