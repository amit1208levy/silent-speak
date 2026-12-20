"""Writes sentences/he_words.txt, the Hebrew words that free reading may use,
with how often each is said: hermitdave/FrequencyWords' 50,000 most frequent
words of Hebrew subtitles (OpenSubtitles 2018; CC BY-SA 4.0), pinned to one
commit and checked against its SHA-256. Only words of two or more Hebrew
letters are kept.

    python -I ios/tools/make_lexicon.py
"""
import hashlib
import os
import re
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


def main() -> None:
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
