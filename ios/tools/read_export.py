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

A whispered recording (the app's whisper option) may also have its sound,
kept only when the app heard the person's whisper in it while their lips
moved: a WAV file (16 kHz mono, 16 bits) whose first sample is `soundOffset`
seconds after the first frame, and what the app measured in it (`hush`: how
far it rose above the room, its share of voice, its share with the lips
moving). In code, clip["sound"] is then the samples (int16), else None: for
training a model that reads whispers, apart from the lips, so that the two
read together.

The file holds video of the person's mouth, and in whispers their voice: keep
it on their own computer.
"""
import io
import json
import sys
import wave
import zipfile

import numpy as np

SIDE = 96
RATE = 16_000
FPS = 25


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


def sound(data, frames, offset):
    """A whispered recording's samples, checked: 16 kHz mono, 16 bits, and
    not longer than its frames from where it begins."""
    with wave.open(io.BytesIO(data)) as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getcomptype()) != (1, 2, RATE, "NONE"):
            raise ValueError("not 16 kHz mono 16-bit sound")
        samples = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    if not 0 <= offset < frames / FPS or len(samples) > (frames / FPS - offset) * RATE + RATE // FPS:
        raise ValueError(f"{len(samples)} samples from {offset} s for {frames} frames")
    return samples


def clips(path):
    with zipfile.ZipFile(path) as z:
        names = {n.split("/")[-1]: n for n in z.namelist()}
        if "clips.json" not in names:
            raise ValueError("not a Silent Speak export: no clips.json")

        def member(name):
            if not isinstance(name, str) or "/" in name or name not in names:
                raise ValueError(f"missing or bad file name: {name!r}")
            return z.read(names[name])

        for c in json.loads(z.read(names["clips.json"])):
            name = c["file"]
            data = member(name)
            frames = cut(data, c["frames"]) if name.endswith(".jpg") else np.load(io.BytesIO(data), allow_pickle=False)
            if frames.dtype != np.uint8 or frames.shape[1:] != (SIDE, SIDE) or len(frames) != c["frames"]:
                raise ValueError(f"unexpected frames in {name}: {frames.dtype} {frames.shape}")
            offset = float(c.get("soundOffset") or 0)
            heard = sound(member(c["sound"]), len(frames), offset) if c.get("sound") is not None else None
            yield {"text": c["text"], "test": c["test"], "date": c["date"], "frames": frames,
                   "sound": heard, "sound_offset": offset, "hush": c.get("hush") if heard is not None else None}


def main(paths):
    n = test = frames = whispers = heard = 0
    for c in (c for path in paths for c in clips(path)):
        n += 1
        test += c["test"]
        frames += len(c["frames"])
        if c["sound"] is not None:
            whispers += 1
            heard += len(c["sound"])
    print(f"{n} recordings ({test} of test sentences), {frames / FPS / 60:.1f} minutes")
    if whispers:
        print(f"{whispers} whispered with their sound, {heard / RATE / 60:.1f} minutes of it")


if __name__ == "__main__":
    main(sys.argv[1:])
