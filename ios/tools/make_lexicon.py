"""Writes sentences/he_words.txt (or en_words.txt), the words that free
reading may use, with how often each is said: hermitdave/FrequencyWords'
50,000 most frequent words of Hebrew (English) subtitles (OpenSubtitles
2018; CC BY-SA 4.0), pinned to one commit and checked against its SHA-256.
Hebrew: only words of two or more Hebrew letters are kept. English: words of
Latin letters (a and i the only ones of one letter); the subtitles' split
contractions (don + t) are joined again as the app writes them (dont).

    python -I ios/tools/make_lexicon.py        # Hebrew
    python -I ios/tools/make_lexicon.py en     # English
"""
import hashlib
import os
import re
import sys
import urllib.request

COMMIT = "525f9b560de45753a5ea01069454e72e9aa541c6"
URL = f"https://raw.githubusercontent.com/hermitdave/FrequencyWords/{COMMIT}/content/2018/he/he_50k.txt"
SHA256 = "0069e931eb1ca0aaf638ea806b0d9d5810d787c51ada944da564a2fb213af41d"
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "sentences", "he_words.txt")
HEADER = (
    "# Hebrew words and how often each is said, for free reading.\n"
    "# From hermitdave/FrequencyWords (content/2018/he/he_50k.txt, commit "
    + COMMIT[:12]
    + "),\n# built from OpenSubtitles 2018. Licence: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).\n"
    "# Made by ios/tools/make_lexicon.py; words of two or more Hebrew letters only.\n"
)


EN_URL = f"https://raw.githubusercontent.com/hermitdave/FrequencyWords/{COMMIT}/content/2018/en/en_50k.txt"
EN_SHA256 = "5351ff405b1126ef555791dd4d9798a48e3e9a501a9fc481a9da957752cfb458"
EN_OUT = os.path.join(os.path.dirname(__file__), "..", "..", "sentences", "en_words.txt")
EN_HEADER = (
    "# English words and how often each is said, for free reading.\n"
    "# From hermitdave/FrequencyWords (content/2018/en/en_50k.txt, commit "
    + COMMIT[:12]
    + "),\n# built from OpenSubtitles 2018. Licence: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).\n"
    "# Made by ios/tools/make_lexicon.py en; contractions joined as the app writes them (dont).\n"
)
# The subtitles split "don't" into "don" and "t" (the t mostly lost): these
# stems are the contraction almost always.
NOT = {"don": "dont", "didn": "didnt", "doesn": "doesnt", "isn": "isnt", "wasn": "wasnt", "aren": "arent",
       "couldn": "couldnt", "wouldn": "wouldnt", "shouldn": "shouldnt", "haven": "havent", "hasn": "hasnt",
       "weren": "werent", "ain": "aint", "mustn": "mustnt", "needn": "neednt"}
# The other split endings ('m, 're, 've, 'll, 'd), shared among the words
# that end with them most often (a rough guess; only for free reading).
SHARED = {"m": {"im": 1.0}, "re": {"youre": 0.5, "theyre": 0.25},
          "ve": {"ive": 0.5, "youve": 0.25, "weve": 0.15, "theyve": 0.1},
          "ll": {"ill": 0.4, "youll": 0.3, "itll": 0.15}, "d": {"id": 0.5, "youd": 0.2}}


def english(text: str) -> list:
    counts = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[1].isdigit():
            continue
        w, n = parts[0], int(parts[1])
        if w in SHARED:
            for word, share in SHARED[w].items():
                counts[word] = counts.get(word, 0) + int(n * share)
            continue
        w = NOT.get(w, w)
        if re.fullmatch("[a-z]{2,}|a|i", w):
            counts[w] = counts.get(w, 0) + n
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def main() -> None:
    if sys.argv[1:] == ["en"]:
        data = urllib.request.urlopen(EN_URL, timeout=60).read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != EN_SHA256:
            raise SystemExit(f"unexpected contents (sha256 {digest})")
        rows = [f"{w} {n}" for w, n in english(data.decode("utf-8")) if n > 0]
        with open(EN_OUT, "w", encoding="utf-8") as f:
            f.write(EN_HEADER + "\n".join(rows) + "\n")
        print(f"{len(rows)} words -> {os.path.normpath(EN_OUT)}")
        return
    data = urllib.request.urlopen(URL, timeout=60).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"unexpected contents (sha256 {digest})")
    rows = []
    for line in data.decode("utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and re.fullmatch("[\u05d0-\u05ea]{2,}", parts[0]) and parts[1].isdigit():
            rows.append(f"{parts[0]} {parts[1]}")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(HEADER + "\n".join(rows) + "\n")
    print(f"{len(rows)} words -> {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
