"""Read lips from a video file:  python -m silentspeak.cli clip.mp4 [more.mp4 ...]"""

import argparse
import os
from pathlib import Path

from .engine import LipReader, mouth_crops
from .landmarks import FacePoints, read_video
from .phrasebook import PhraseBook

DATA = Path(os.environ.get("SILENTSPEAK_DATA", Path(__file__).resolve().parent.parent / "data"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--nbest", type=int, default=3)
    ap.add_argument("--phrases", action="store_true", help="also match your enrolled phrases")
    args = ap.parse_args()
    reader, faces = LipReader(), FacePoints()
    book = PhraseBook(DATA / "phrases") if args.phrases else None
    for v in args.videos:
        frames = read_video(v)
        crops = mouth_crops(frames, faces(frames))
        print(f"{v}:")
        for i, t in enumerate(reader.transcribe(crops, nbest=args.nbest)):
            print(f"  {'>' if i == 0 else ' '} {t}")
        if book and book.phrases:
            for m in book.match(reader.features(crops)):
                print(f"    phrase: {m['label']}  (distance {m['distance']})")
    faces.close()


if __name__ == "__main__":
    main()
