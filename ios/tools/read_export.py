"""Reads a recordings file exported from the app (Train tab, "export to a
computer"): a zip of clips.json and one NumPy file per recording, the mouth
crops (frames x 96 x 96, uint8 grey, 25 frames a second) the reading model
sees. For training more of the model than the phone can (its top layers).

    python tools/read_export.py SilentSpeak-....zip

prints what is in it; in code, `for clip in clips(path)` gives each
recording's text, frames and whether it is a test sentence (keep those out
of training, as the phone does).

The file holds video of the person's mouth: keep it on their own computer.
"""
import io
import json
import sys
import zipfile

import numpy as np

SIDE = 96


def clips(path):
    with zipfile.ZipFile(path) as z:
        names = {n.split("/")[-1]: n for n in z.namelist()}
        if "clips.json" not in names:
            raise ValueError("not a Silent Speak export: no clips.json")
        for c in json.loads(z.read(names["clips.json"])):
            name = c["file"]
            if "/" in name or name not in names:
                raise ValueError(f"missing or bad file name: {name!r}")
            frames = np.load(io.BytesIO(z.read(names[name])), allow_pickle=False)
            if frames.dtype != np.uint8 or frames.shape[1:] != (SIDE, SIDE) or len(frames) != c["frames"]:
                raise ValueError(f"unexpected frames in {name}: {frames.dtype} {frames.shape}")
            yield {"text": c["text"], "test": c["test"], "date": c["date"], "frames": frames}


def main(path):
    n = test = frames = 0
    for c in clips(path):
        n += 1
        test += c["test"]
        frames += len(c["frames"])
    print(f"{n} recordings ({test} of test sentences), {frames / 25 / 60:.1f} minutes")


if __name__ == "__main__":
    main(sys.argv[1])
