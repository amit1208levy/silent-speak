"""Check the Core ML models that convert_encoder.py and convert_reader.py make
against PyTorch, on a Mac (Core ML runs nowhere else): are the numbers the
same on every kind of chip, does English mode read the same words, and how
long does a reading take.

Run from the repository root:  python ios/tools/check_reader.py DIR
DIR is where the models are. The clip is a drawn mouth, nobody's.
"""
import sys
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from silentspeak.engine import LipReader, to_tensor  # noqa: E402

UNITS = {"cpu": ct.ComputeUnit.CPU_ONLY, "cpu+gpu": ct.ComputeUnit.CPU_AND_GPU,
         "cpu+ne": ct.ComputeUnit.CPU_AND_NE, "all": ct.ComputeUnit.ALL}


def drawn(frames: int) -> np.ndarray:
    """A drawn mouth that opens and closes: (frames, 96, 96) uint8."""
    y, x = np.mgrid[0:96, 0:96]
    dx, dy = x - 48, y - 48
    out = []
    for i in range(frames):
        o = [0, 3, 6, 9, 12, 8, 4, 1, 0, 0, 5, 10, 7, 2][i * (2 + i // 25 % 3) % 14]
        w = [24, 24, 20, 16, 22, 26][i // 11 % 6]
        lips = dx * dx * (8 + o) ** 2 + dy * dy * w * w <= w * w * (8 + o) ** 2
        hole = dx * dx * o * o + dy * dy * (w - 6) ** 2 < (w - 6) ** 2 * o * o
        f = np.where(lips, 95, 150 + (3 * x + 5 * y) % 7)
        out.append(np.where(hole, 25, f).astype(np.uint8))
    return np.stack(out)


def greedy(step, eos: int, limit: int) -> tuple[list[int], list[float]]:
    ys, took = [eos], []
    for _ in range(limit):
        t = time.perf_counter()
        nxt = int(np.argmax(step(ys)))
        took.append(time.perf_counter() - t)
        if nxt == eos:
            break
        ys.append(nxt)
    return ys[1:], took


def main(folder: str) -> None:
    at = Path(folder)
    reader = LipReader(beam_size=1)
    model, eos = reader.model.requires_grad_(False), len(reader.tokens) - 1
    clips = {t: drawn(t) for t in (50, 120, 250)}
    with torch.no_grad():
        right = {t: model.encoder(to_tensor(c).unsqueeze(1), None)[0].numpy() for t, c in clips.items()}

        def torch_step(memory):
            m = torch.from_numpy(memory)

            def step(ys):
                n = len(ys)
                mask = torch.tril(torch.ones(n, n, dtype=torch.bool))[None]
                return model.decoder.forward_one_step(torch.tensor([ys]), mask, m)[0][0].numpy()
            return step

        words = {t: greedy(torch_step(m), eos, 24)[0] for t, m in right.items()}
        ids = {t: model.ctc.ctc_lo(torch.from_numpy(m)).argmax(-1)[0].tolist() for t, m in right.items()}
    print("PyTorch reads:", {t: len(w) for t, w in words.items()}, "tokens")

    for package in sorted(at.glob("LipEncoder*.mlpackage")):
        for unit, u in UNITS.items():
            t0 = time.perf_counter()
            enc = ct.models.MLModel(str(package), compute_units=u)
            loaded = time.perf_counter() - t0
            for t, c in clips.items():
                x = to_tensor(c).unsqueeze(1).numpy()
                took = []
                for _ in range(2):
                    t0 = time.perf_counter()
                    f = enc.predict({"mouth": x})["features"]
                    took.append(time.perf_counter() - t0)
                a, b = f[0].astype(np.float64), right[t][0].astype(np.float64)
                cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
                got, _ = greedy(torch_step(f.astype(np.float32)), eos, 24)
                print(f"{package.stem} {unit}: {t} frames, load {loaded:.1f}s, first {took[0]:.2f}s, again {took[1]:.2f}s, "
                      f"finite {np.isfinite(f).all()}, largest difference {np.abs(a - b).max():.3f}, "
                      f"likeness mean {cos.mean():.4f} least {cos.min():.4f}, same words {got == words[t]}", flush=True)

    for package in sorted(at.glob("LipDecoder*.mlpackage")):
        for unit, u in UNITS.items():
            t0 = time.perf_counter()
            dec = ct.models.MLModel(str(package), compute_units=u)
            loaded = time.perf_counter() - t0
            for t, m in right.items():
                def step(ys, m=m):
                    return dec.predict({"memory": m, "tokens": np.array([ys], np.int32)})["logp"][0]
                got, took = greedy(step, eos, 24)
                _, again = greedy(step, eos, 24)
                with torch.no_grad():
                    p = np.exp(torch_step(m)([eos] + words[t]))
                q = np.exp(step([eos] + words[t]).astype(np.float64))
                print(f"{package.stem} {unit}: {t} frames, load {loaded:.1f}s, {len(took)} steps in {sum(took):.2f}s "
                      f"(slowest {max(took):.2f}s), again {sum(again):.2f}s, same words {got == words[t]}, "
                      f"largest difference in a probability {np.abs(p - q).max():.4f}", flush=True)

    for package in sorted(at.glob("LipCTC*.mlpackage")):
        for unit, u in UNITS.items():
            ctc = ct.models.MLModel(str(package), compute_units=u)
            same = {t: ctc.predict({"memory": m})["ids"][0].tolist() == ids[t] for t, m in right.items()}
            print(f"{package.stem} {unit}: the same {same}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: check_reader.py DIR")
    main(sys.argv[1])
