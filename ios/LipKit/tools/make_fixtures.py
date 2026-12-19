"""Reference outputs from the PyTorch code, for LipKit's tests.

Run from the repository root:
    python ios/LipKit/tools/make_fixtures.py [CLIP.json]
CLIP.json (optional) is a clip saved by the web page's debug export: frames
as JPEG data URLs and four face points per frame; it gives the crop fixture.
Writes small safetensors files into ios/LipKit/Tests/LipKitTests/Fixtures.
"""
import json
import struct
from pathlib import Path

import numpy as np
import torch

from silentspeak.personal import Head

OUT = Path(__file__).resolve().parents[1] / "Tests" / "LipKitTests" / "Fixtures"
DT = {np.float32: "F32", np.int32: "I32", np.uint8: "U8"}


def save(path, arrays, meta):
    header, blobs, off = {}, [], 0
    for k, a in arrays.items():
        a = np.ascontiguousarray(a)
        b = a.tobytes()
        header[k] = {"dtype": DT[a.dtype.type], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    header["__metadata__"] = {k: json.dumps(v) for k, v in meta.items()}
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def ctc_fixture():
    g = torch.Generator().manual_seed(1)
    B, T, C = 4, 12, 6
    lp = torch.randn(B, T, C, generator=g).log_softmax(-1)
    targets = [[1, 2, 2, 3], [4, 5], [1, 1, 1, 1, 1, 1, 1], [3]]   # repeats, short, impossible, single
    lengths = [12, 9, 12, 5]
    flat = torch.tensor([c for t in targets for c in t])
    nll = torch.nn.functional.ctc_loss(lp.transpose(0, 1), flat, torch.tensor(lengths),
                                       torch.tensor([len(t) for t in targets]), reduction="none", zero_infinity=False)
    mean = torch.nn.functional.ctc_loss(lp.transpose(0, 1), flat, torch.tensor(lengths),
                                        torch.tensor([len(t) for t in targets]), reduction="mean", zero_infinity=True)
    save(OUT / "ctc.safetensors", {"lp": lp.numpy().astype(np.float32)},
         {"targets": targets, "lengths": lengths, "nll": [float(v) if torch.isfinite(v) else None for v in nll], "mean": float(mean)})


def head_fixture():
    torch.manual_seed(2)
    d_in, d, n_out = 16, 8, 5
    head = Head(n_out, d_in=d_in, d=d).eval()
    for p in head.parameters():       # make LayerNorm and biases non-trivial too
        torch.nn.init.uniform_(p, -0.5, 0.5)
    x = torch.randn(2, 10, d_in)
    lengths = [10, 7]
    with torch.no_grad():
        y = head(x, torch.tensor(lengths))
    s = {k: v.numpy() for k, v in head.state_dict().items()}
    w = {"norm.weight": s["inp.0.weight"], "norm.bias": s["inp.0.bias"],
         "proj.weight": s["inp.2.weight"], "proj.bias": s["inp.2.bias"],
         "out.weight": s["out.1.weight"], "out.bias": s["out.1.bias"]}
    for layer, name in ((0, "rnn1"), (1, "rnn2")):
        for suffix, direction in (("", "fwd"), ("_reverse", "bwd")):
            bih, bhh = s[f"rnn.bias_ih_l{layer}{suffix}"], s[f"rnn.bias_hh_l{layer}{suffix}"]
            w[f"{name}.{direction}.Wx"] = s[f"rnn.weight_ih_l{layer}{suffix}"]
            w[f"{name}.{direction}.Wh"] = s[f"rnn.weight_hh_l{layer}{suffix}"]
            w[f"{name}.{direction}.b"] = bih + np.concatenate([bhh[:2 * d], np.zeros(d, np.float32)])
            w[f"{name}.{direction}.bhn"] = bhh[2 * d:]
    arrays = {f"w.{k}": v.astype(np.float32) for k, v in w.items()}
    arrays["x"] = x.numpy()
    # padding frames of the second item are not compared: only its 7 real frames
    arrays["y"] = y.numpy()
    save(OUT / "head.safetensors", arrays, {"lengths": lengths, "input": d_in, "hidden": d, "outputs": n_out})




def crop_fixture(clip_json):
    """Real browser frames and face points (some frames without a face), and
    the Python crops for them."""
    import base64
    import cv2
    from silentspeak.engine import mouth_crops
    clip = json.load(open(clip_json))
    frames, points = [], []
    for data_url, p in list(zip(clip["frames"], clip["points"]))[:8]:
        jpg = np.frombuffer(base64.b64decode(data_url.split(",", 1)[1]), np.uint8)
        frames.append(cv2.cvtColor(cv2.imdecode(jpg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
        points.append(None if p is None else np.asarray(p, np.float32))
    crops = mouth_crops(frames, points)
    pts = np.stack([np.full((4, 2), np.nan, np.float32) if p is None else p for p in points])
    save(OUT / "crop.safetensors",
         {"frames": np.stack(frames).astype(np.uint8), "points": pts, "crops": crops.astype(np.uint8)},
         {"note": "frames RGB; points NaN where no face was found"})


if __name__ == "__main__":
    import sys
    OUT.mkdir(parents=True, exist_ok=True)
    ctc_fixture()
    head_fixture()
    if len(sys.argv) > 1:
        crop_fixture(sys.argv[1])
    print("fixtures written to", OUT)
