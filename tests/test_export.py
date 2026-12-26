"""An export of the app with whispered recordings in it: the reader gives each
one's sound, checked, and the others as before."""

import io
import json
import struct
import zipfile

import numpy as np
import pytest

from silentspeak import sounds

read_export = sounds.tool("read_export")


def wav(samples, rate=16_000, channels=1):
    """As the app writes it (Sounds.wav): 16-bit PCM."""
    pcm = np.asarray(samples, "<i2").tobytes()
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, channels, rate,
            rate * 2 * channels, 2 * channels, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm)


def npy(frames):
    b = io.BytesIO()
    np.save(b, np.zeros((frames, 96, 96), np.uint8))
    return b.getvalue()


HUSH = {"version": 1, "frames": 45, "room": -71.0, "lift": 22.5, "heard": 30, "voiced": 0.0, "withMouth": 0.97,
        "mouth": 14.0, "sync": 0.6, "lag": -1}


def export(path, listed, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr("recordings/" + name, data)
        z.writestr("recordings/clips.json", json.dumps(listed, ensure_ascii=False))
    return path


def clip(file, frames=50, **more):
    return {"date": "2026-12-26T20:00:00Z", "file": file, "frames": frames, "language": "he", "test": False,
            "text": "אני רוצה מים", **more}


def test_a_whisper_comes_with_its_sound(tmp_path):
    said = (np.arange(30_400) % 200 - 100).astype(np.int16)        # 1.9 s, from 0.04 s after the first frame
    path = export(tmp_path / "e.zip",
                  [clip("a.npy", sound="a.wav", soundOffset=0.04, hush=HUSH, mic="MicrophoneBuiltIn · Front"),
                   clip("b.npy")],
                  {"a.npy": npy(50), "a.wav": wav(said), "b.npy": npy(50)})
    whispered, silent = read_export.clips(path)
    assert whispered["sound"].dtype == np.int16 and np.array_equal(whispered["sound"], said)
    assert whispered["sound_offset"] == pytest.approx(0.04) and whispered["hush"] == HUSH
    assert silent["sound"] is None and silent["hush"] is None and silent["sound_offset"] == 0


@pytest.mark.parametrize("name, data, offset", [
    ("stereo", wav(np.zeros(1000), channels=2), 0),
    ("44 kHz", wav(np.zeros(1000), rate=44_100), 0),
    ("too long", wav(np.zeros(2 * 16_000 + 1000)), 0),
    ("starts after the end", wav(np.zeros(100)), 2.5),
    ("not a wav", b"RIFF....nothing", 0),
])
def test_a_wrong_sound_is_refused(tmp_path, name, data, offset):
    path = export(tmp_path / "e.zip", [clip("a.npy", sound="a.wav", soundOffset=offset, hush=HUSH)],
                  {"a.npy": npy(50), "a.wav": data})
    with pytest.raises(Exception):
        list(read_export.clips(path))


@pytest.mark.parametrize("sound", ["b.wav", "../a.wav", 3])
def test_a_missing_sound_is_refused(tmp_path, sound):
    path = export(tmp_path / "e.zip", [clip("a.npy", sound=sound, hush=HUSH)],
                  {"a.npy": npy(50), "a.wav": wav(np.zeros(100))})
    with pytest.raises(ValueError):
        list(read_export.clips(path))


def test_says_how_much_was_whispered(tmp_path, capsys):
    path = export(tmp_path / "e.zip", [clip("a.npy", sound="a.wav", hush=HUSH), clip("b.npy")],
                  {"a.npy": npy(50), "a.wav": wav(np.zeros(24_000)), "b.npy": npy(50)})
    read_export.main([str(path)])
    out = capsys.readouterr().out
    assert "2 recordings" in out and "1 whispered with their sound" in out
