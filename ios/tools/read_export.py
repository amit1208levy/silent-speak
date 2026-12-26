"""Reads a recordings file exported from the app (Train tab, "export to a
computer"): a zip of clips.json and one file per recording, the mouth crops
(96 x 96 grey, 25 frames a second) the reading model sees. They lie side by
side in one JPEG (LipKit's MouthSheet; reading it needs opencv), or, from
older versions of the app, in a NumPy file (frames x 96 x 96, uint8). For
training more of the model than the phone can (its top layers).

    python tools/read_export.py SilentSpeak-....zip [more of them ..]

prints what is in it; in code, `for clip in clips(path)` gives each
recording's text, frames and whether it is a test sentence (keep those out
of training, as the phone does). The app divides a big export into several
files, each complete in itself.

The file holds video of the person's mouth: keep it on their own computer.
"""
import io
import json
import sys
import zipfile

import numpy as np

SIDE = 96


def cut(jpeg, count):
    """The crops in a recording's picture, row after row; the last row is
    filled up with copies of the last crop."""
    import cv2

    sheet = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_UNCHANGED)
    if sheet is None or sheet.ndim != 2 or any(n % SIDE for n in sheet.shape):
        raise ValueError("not a picture of mouth crops")
    rows, columns = (n // SIDE for n in sheet.shape)
    if not (rows - 1) * columns < count <= rows * columns:
        raise ValueError(f"a picture of {rows} x {columns} crops for {count} frames")
    return sheet.reshape(rows, SIDE, columns, SIDE).swapaxes(1, 2).reshape(-1, SIDE, SIDE)[:count]


def clips(path):
    with zipfile.ZipFile(path) as z:
        names = {n.split("/")[-1]: n for n in z.namelist()}
        if "clips.json" not in names:
            raise ValueError("not a Silent Speak export: no clips.json")
        for c in json.loads(z.read(names["clips.json"])):
            name = c["file"]
            if "/" in name or name not in names:
                raise ValueError(f"missing or bad file name: {name!r}")
            data = z.read(names[name])
            frames = cut(data, c["frames"]) if name.endswith(".jpg") else np.load(io.BytesIO(data), allow_pickle=False)
            if frames.dtype != np.uint8 or frames.shape[1:] != (SIDE, SIDE) or len(frames) != c["frames"]:
                raise ValueError(f"unexpected frames in {name}: {frames.dtype} {frames.shape}")
            yield {"text": c["text"], "test": c["test"], "date": c["date"], "frames": frames}


def main(paths):
    n = test = frames = 0
    for c in (c for path in paths for c in clips(path)):
        n += 1
        test += c["test"]
        frames += len(c["frames"])
    print(f"{n} recordings ({test} of test sentences), {frames / 25 / 60:.1f} minutes")


if __name__ == "__main__":
    main(sys.argv[1:])
