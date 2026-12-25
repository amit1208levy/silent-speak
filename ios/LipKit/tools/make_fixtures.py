"""Reference outputs from the PyTorch code, for LipKit's tests.

Run from the repository root:
    PYTHONPATH=. python ios/LipKit/tools/make_fixtures.py [CLIP.json]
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


def deep_fixture():
    """A tiny deep reader in the phone's three files (silentspeak/phone.py), and
    what silentspeak/deep.py computes and reads with it."""
    import copy

    from silentspeak import deep, phone, sounds                # first: they put third_party on the path
    from silentspeak.make_word_model import build
    from silentspeak.wordbeam import Lexicon, OwnWords, WordModel, pronunciations, read
    from espnet.nets.pytorch_backend.backbones.modules.resnet import BasicBlock
    from espnet.nets.pytorch_backend.transformer.encoder import Encoder

    nn = torch.nn
    torch.manual_seed(3)
    WIDTH = 132                                                # over 128: its matrices are kept as in a real one
    enc = Encoder(idim=0, attention_dim=WIDTH, attention_heads=4, linear_units=WIDTH, num_blocks=2, input_layer="conv3d",
                  dropout_rate=0.0, positional_dropout_rate=0.0, macaron_style=True, encoder_attn_layer_type="rel_mha",
                  use_cnn_module=True, cnn_module_kernel=7, relu_type="swish")
    # The image layers with few channels, each block as in the real ones.
    first, trunk = enc.frontend.frontend3D, enc.frontend.trunk
    first[0], first[1] = nn.Conv3d(1, 4, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False), nn.BatchNorm3d(4)
    trunk.inplanes = 4
    for k, planes in enumerate((4, 6, 8, 16)):
        setattr(trunk, f"layer{k + 1}", trunk._make_layer(BasicBlock, planes, 2, stride=1 if k == 0 else 2))
    enc.embed[0] = nn.Linear(16, WIDTH)
    for m in enc.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            for x, low, high in ((m.weight, 0.7, 1.3), (m.bias, -0.2, 0.2), (m.running_mean, -0.2, 0.2), (m.running_var, 0.5, 1.5)):
                nn.init.uniform_(x, low, high)
    enc.eval()
    mouth = deep.to_tensor(phone._nobodys_mouth())[None]
    with torch.no_grad():                                      # frames that look different, and attention that chooses between them
        first[0].weight -= first[0].weight.mean(2, keepdim=True)          # sees what moves
        moved = first[0](mouth).transpose(0, 1).flatten(1)
        first[1].running_mean.copy_(moved.mean(1))
        first[1].running_var.copy_(moved.var(1) / 9)
        seen = enc.frontend(mouth)[0]
        enc.embed[0].weight *= 0.5 / seen.std(0)
        enc.embed[0].bias.copy_(-enc.embed[0].weight @ seen.mean(0))
        for layer in enc.encoders:
            look = layer.self_attn
            for x in (look.linear_q.weight, look.linear_pos.weight, look.pos_bias_u, look.pos_bias_v, look.linear_out.weight):
                x *= 2
    published = copy.deepcopy(enc.state_dict())
    net = deep.SoundNet(copy.deepcopy(enc))
    with torch.no_grad():                                      # "training": a thin change to every matrix, any to the rest
        for k, p in net.named_parameters():
            if k.startswith("encoder.frontend"):
                continue
            p += (0.1 * torch.randn(p.shape[0], 3) @ torch.randn(3, p.shape[1]) if p.ndim == 2 else 0.1 * torch.randn_like(p))
    person = {"kind": deep.KIND, "format": 1, "language": "he", "encoder": deep.ENCODER["sha256"],
              "network": deep.small(net, published, rank=4), "about": {"clips": 3, "minutes": 0.5, "trained": "2026-01-01"},
              "said": {"מים": {"majim": 2, "maim": 1}, "כל": {"kal": 2}},
              "sentences": ["אני רוצה לשתות מים", "כל הילדים באים עם אמא", "הוא בא הביתה עם אבא"]}
    (OUT / "deep_encoder.safetensors").write_bytes(phone.encoder_file(enc))
    (OUT / "deep_person.safetensors").write_bytes(phone.person_file(person, "מודל לבדיקה", copy.deepcopy(enc)))

    # What the network computes with its numbers as the two files hold them.
    state = enc.state_dict()
    for k, w in state.items():
        if phone._matrix(k, w):
            q, scale = phone.in_8_bits(w)
            state[k] = (q * scale[:, None]).view(w.shape)
    enc.load_state_dict(state)
    net = deep.grown(person["network"], enc)
    state = net.state_dict()
    for k in [k.removesuffix(".running_var") for k in state if k.endswith(".running_var")]:
        conv = k.replace(".bn", ".conv").replace("conv_module.norm", "conv_module.depthwise_conv")
        conv = conv.removesuffix(".1") + ".0" if conv.endswith(".1") else conv
        w, b = phone._folded(state, conv, k)                   # the batch norm in the convolution before it
        state |= {conv + ".weight": w, conv + ".bias": 0 * b, k + ".weight": 0 * b + 1, k + ".bias": b,
                  k + ".running_mean": 0 * b, k + ".running_var": 0 * b + 1 - 1e-5}
    state = {k: v if phone._matrix(k.removeprefix("encoder."), v) or "running" in k or not v.is_floating_point() else v.half().float()
             for k, v in state.items() if k in net.state_dict()}
    net.load_state_dict(state)
    order = [*range(24), *range(22, 0, -1), *range(0, 24, 2), *[7] * 5, *range(3, 13)]     # frames of the file's own drawing
    arrays = {"order": np.array(order, np.int32), "reads": phone.exact(net, phone._nobodys_mouth()[order])}

    # What is read in made-up clips, where some sounds look like others.
    lines = ["אני לא רוצה ללכת הביתה", "אני אומר לו את זה", "כל הילדים באים עם אמא", "יש לו קול יפה", "אם אתה רוצה תבוא",
             "אתה לא בא איתי", "אני רוצה לשתות מים", "הוא בא הביתה עם אבא", "מה אתה עושה היום", "היום אני לא עובד",
             "תן לו את המים", "אני בא אם אתה בא", "הוא לא אומר מה הוא עושה", "יש לי מים קרים"]
    model = build([s for i, s in enumerate(lines) for _ in range(3 + i % 5)], min_count=2, keep2=1, keep3=1)
    for k, bits in (("bp", 7), ("bb", 7), ("tp", 14)):         # as the file rounds them
        (low, step), which = phone.few(model[k], bits)
        model[k] = (low + step * which).astype(np.float32)
    (OUT / "deep_words.bin").write_bytes(phone.words_file(model))
    words, outputs = WordModel(model), len(sounds.OUTPUTS) + 1
    lexicon = Lexicon(pronunciations(deep.ways_to_say(words, person["said"]), words, sounds.NUMBER), outputs, words.unigram)
    own, rng, clips = OwnWords(person["sentences"], words), np.random.default_rng(6), []
    known = lines[::2] + ["אני רוצה לשתות, מים!"]
    reader = deep.DeepReader.__new__(deep.DeepReader)          # only closest() is used, which needs nothing of it
    for text in ("אני רוצה לשתות מים", "אתה לא אומר לו מה הוא עושה", "יש לי קול יפה", "היום כל הילדים באים הביתה",
                 "אני לא בא עם אבא", "תן לי מים קרים"):
        y = sounds.encode([sounds.word(w) for w in text.split()])
        path = [s for c in y for s in ([0] * int(rng.integers(0, 2)) + [c] * int(rng.integers(1, 4)))] + [0]
        x = rng.normal(size=(len(path), outputs)) * 1.2
        x[np.arange(len(path)), path] += 4
        lp = torch.from_numpy(x.astype(np.float32)).log_softmax(-1).numpy()
        near = reader.closest(lp, [*known, *person["sentences"]], top=3)
        by_itself = "".join(sounds.OUTPUTS[c - 1] for c, b in zip(lp.argmax(1), [0, *lp.argmax(1)]) if c and c != b)
        clips.append({"said": text, "itself": by_itself, "free": [r.text for r in read(lp, lexicon, words, own=own, top=5)],
                      "closest": [n["text"] for n in near], "sure": near[0]["sure"], "against": deep._unlikely(lp, [y])[0]})
        arrays[f"clip{len(clips) - 1}"] = lp
    save(OUT / "deep.safetensors", arrays, {"known": known, "clips": clips})
    for c in clips:
        print(c)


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


def nobody(to: Path):
    """A deep model of nobody's lips at its real size, 45 MB, not committed:
    CI tries the files it makes for the app with it, on an Apple GPU."""
    from silentspeak import deep, phone                        # first: they put third_party on the path

    torch.manual_seed(0)
    encoder, changes = deep.published_encoder(), {}
    for k, w in encoder.state_dict().items():
        if phone._matrix(k, w):
            rows, columns = w.flatten(1).shape
            thin = 0.2 * float(w.std()) / 8                    # 64 products: a fifth of what the matrix holds
            changes[k] = [thin * torch.randn(rows, 64), torch.randn(64, columns)]
    head = {"norm.weight": torch.ones(768), "norm.bias": torch.zeros(768),
            "out.weight": 0.15 * torch.randn(deep.STEPS * 30, 768), "out.bias": torch.zeros(deep.STEPS * 30)}
    person = {"kind": deep.KIND, "format": 1, "language": "he", "encoder": deep.ENCODER["sha256"],
              "network": {"encoder": changes, "head": head}, "said": {}, "sentences": ["אני רוצה לשתות מים"],
              "about": {"clips": 0, "minutes": 0, "trained": "2026-01-01"}}
    to.write_bytes(phone.person_file(person, "nobody", encoder))


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "nobody":
        nobody(Path(sys.argv[2]))
        sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    ctc_fixture()
    head_fixture()
    deep_fixture()
    if len(sys.argv) > 1:
        crop_fixture(sys.argv[1])
    print("fixtures written to", OUT)
