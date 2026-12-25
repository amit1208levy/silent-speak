"""The deep reader's files for the iPhone app (LipKit's DeepReader.swift reads them).

    python -m silentspeak.phone OUT_DIR
        What every person's model needs, for the app's build: the published
        encoder (deep_encoder.safetensors) and the Hebrew word model
        (he_trigrams.bin). Nothing personal.
    python -m silentspeak.deep phone OUT.lips --name NAME [--from MODEL.pt]
        One person's model: what training changed in that encoder, and the
        sentences it learned from. It is not encrypted; the app keeps it so.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

from . import deep, sounds

KIND = "silent speak deep reader for the phone"
_TYPES = {"float32": "F32", "float16": "F16", "int8": "I8", "uint8": "U8"}


def safetensors(arrays: dict[str, np.ndarray], about: dict[str, str]) -> bytes:
    """Arrays and notes in the safetensors format: numbers only, nothing that can run."""
    header, at = {"__metadata__": about}, 0
    for name, a in arrays.items():
        header[name] = {"dtype": _TYPES[a.dtype.name], "shape": list(a.shape), "data_offsets": [at, at + a.nbytes]}
        at += a.nbytes
    text = json.dumps(header, ensure_ascii=False).encode()
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text + b"".join(np.ascontiguousarray(a).tobytes() for a in arrays.values())


# ----------------------------------------------------------------- the network

def _half(x: torch.Tensor) -> np.ndarray:
    return x.detach().float().numpy().astype(np.float16)


def _folded(state: dict, conv: str, norm: str) -> tuple[torch.Tensor, torch.Tensor]:
    """A convolution's weights and bias with the batch norm after it folded in."""
    of = lambda k: state[k].double()                           # so that every processor gets the same 16 bits
    w = of(conv + ".weight")
    gain = of(norm + ".weight") / (of(norm + ".running_var") + 1e-5).sqrt()
    bias = of(conv + ".bias") if conv + ".bias" in state else 0.0
    return w * gain.view(-1, *[1] * (w.ndim - 1)), of(norm + ".bias") + (bias - of(norm + ".running_mean")) * gain


def _matrix(name: str, w: torch.Tensor) -> bool:
    """Whether the person's file holds a weight as a small change to the published one (deep.small)."""
    return not name.startswith("frontend.") and name.endswith(".weight") and w.ndim > 1 and min(w.flatten(1).shape) > 128


def in_8_bits(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A matrix as whole numbers from -127 to 127, and what one is worth in each row."""
    w = w.float().flatten(1)
    scale = w.abs().amax(1).clamp(min=1e-12) / 127
    return (w / scale[:, None]).round().to(torch.int8), scale


def encoder_file(encoder: torch.nn.Module) -> bytes:
    """The published encoder: its big matrices in 8 bits with a scale for each
    row, and its image layers. The rest comes with each person's model."""
    state, arrays = encoder.state_dict(), {}

    def image(name: str, conv: str, norm: str):
        w, b = _folded(state, "frontend." + conv, "frontend." + norm)
        w = w[:, 0] if w.ndim == 5 else w                      # five frames at once: five channels
        arrays[f"image.{name}.weight"], arrays[f"image.{name}.bias"] = _half(w.permute(0, 2, 3, 1)), _half(b)

    image("first", "frontend3D.0", "frontend3D.1")
    for k in range(8):
        block = f"trunk.layer{k // 2 + 1}.{k % 2}"
        image(f"{k}.one", block + ".conv1", block + ".bn1")
        image(f"{k}.two", block + ".conv2", block + ".bn2")
        if f"frontend.{block}.downsample.0.weight" in state:
            image(f"{k}.side", block + ".downsample.0", block + ".downsample.1")
    for name, w in state.items():
        if _matrix(name, w):
            arrays[name + ".q"], arrays[name + ".scale"] = (x.numpy() for x in in_8_bits(w))
    return safetensors(arrays, {"encoder": deep.ENCODER["sha256"], "format": "1"})


def _nobodys_mouth(frames: int = 24) -> np.ndarray:
    """A drawing of a mouth that opens and closes: what the app tries a new model on."""
    y, x = np.mgrid[0:96, 0:96] - 47.5
    out = []
    for t in range(frames):
        wide, tall = 25 + 4 * np.cos(0.5 * t), 7 + 6 * np.sin(0.8 * t)
        lips = np.exp(-6 * np.maximum((x / (wide + 5)) ** 2 + (y / (tall + 7)) ** 2 - 1, 0))
        inside = (x / wide) ** 2 + (y / max(tall, 0.5)) ** 2 < 1
        out.append(np.where(inside, 25, 165 + 12 * np.cos(x / 25) - 0.2 * y - 60 * lips))
    return np.clip(np.stack(out), 0, 255).astype(np.uint8)


@torch.no_grad()
def exact(net: deep.SoundNet, crops: np.ndarray) -> np.ndarray:
    """deep.logprobs in 32 bits, whatever this processor would rather use."""
    return net(net.encoder.frontend(deep.to_tensor(crops)[None]), torch.tensor([len(crops)]))[0].numpy()


def person_file(person: dict, name: str, encoder: torch.nn.Module) -> bytes:
    """A person's model (deep.train) for the app, by this name. It takes over the encoder it is given."""
    deep.check(person)
    state = encoder.state_dict()
    for k, w in state.items():                                 # as the phone holds it
        if _matrix(k, w):
            q, scale = in_8_bits(w)
            state[k] = (q * scale[:, None]).view(w.shape)
    encoder.load_state_dict(state)
    net = deep.grown(person["network"], encoder)
    state, arrays = net.encoder.state_dict(), {}
    for k, parts in person["network"]["encoder"].items():
        if _matrix(k, state[k]):
            arrays[k + ".up"], arrays[k + ".down"] = _half(parts[0]), _half(parts[1])
    for k, v in state.items():                                 # small ones, whole
        if ".conv_module.norm." in k or k.startswith("frontend.") or _matrix(k, v) or not v.is_floating_point():
            continue
        if k.endswith("depthwise_conv.weight"):
            conv = k.removesuffix(".weight")
            w, b = _folded(state, conv, conv.replace("depthwise_conv", "norm"))
            arrays[conv + ".weight"], arrays[conv + ".bias"] = _half(w.permute(0, 2, 1)), _half(b)
        elif not k.endswith("depthwise_conv.bias"):
            arrays[k] = _half(v)
    for k in ("norm.weight", "norm.bias", "out.weight", "out.bias"):
        arrays["head." + k] = _half(net.state_dict()[k])
    arrays["check.mouth"] = _nobodys_mouth()
    arrays["check.reads"] = exact(net, arrays["check.mouth"])
    text = lambda x: json.dumps(x, ensure_ascii=False)
    return safetensors(arrays, {
        "kind": KIND, "format": "1", "language": person["language"], "encoder": person["encoder"], "name": name,
        "sounds": sounds.SOUNDS, "steps": str(deep.STEPS), "sentences": text(person["sentences"]),
        "said": text(person["said"]), "about": text(person["about"])})


# -------------------------------------------------------------- the word model

def few(x: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Evenly spaced values (the lowest, and the step between two), and which of them each number is nearest to."""
    low, step = float(x.min()), max(float(x.max() - x.min()), 1e-6) / ((1 << bits) - 1)
    return np.array([low, step], np.float32), np.round((x - low) / step).astype(np.uint32)


def words_file(model: dict[str, np.ndarray]) -> bytes:
    """The word model (make_word_model.build) in about a fifth of its size: of
    a pair of words, the second one and its two numbers in 32 bits; the same
    for a triple. With the sounds of each word, by the dictionary's rules."""
    f, i = np.float32, np.uint32
    words = str(model["words"]).split("\n")
    V = len(words)
    if V > 1 << 18:
        raise ValueError("too many words for this format")
    bk, tk = model["bk"], model["tk"]
    p_levels, p = few(model["bp"], 7)
    b_levels, b = few(model["bb"], 7)
    t_levels, t = few(model["tp"], 14)
    pair_of = np.searchsorted(bk, tk // V)
    if len(tk) and not (bk[np.minimum(pair_of, len(bk) - 1)] == tk // V).all():
        raise ValueError("a triple whose pair is not in the model")
    names = [w.encode() for w in words]
    said = [bytes(sounds.NUMBER[s] for s in sounds.word(w)) if w[0] != "<" else b"" for w in words]
    ends = lambda parts: np.cumsum([0, *map(len, parts)]).astype(i)
    blocks = [
        p_levels, b_levels, t_levels, model["uni"].astype(f), model["ubo"].astype(f),
        np.searchsorted(bk // V, np.arange(V + 1)).astype(i), (bk % V).astype(i) | p << 18 | b << 25,
        np.searchsorted(pair_of, np.arange(len(bk) + 1)).astype(i), (tk % V).astype(i) | t << 18,
        ends(names), np.array(sorted(range(V), key=names.__getitem__), i), ends(said)]
    head = [V, words.index("<s>"), words.index("</s>"), len(bk), len(tk), sum(map(len, names)), sum(map(len, said))]
    return b"SSW1" + np.array(head, i).tobytes() + b"".join(x.tobytes() for x in blocks) + b"".join(names) + b"".join(said)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        sys.exit("usage: python -m silentspeak.phone OUT_DIR")
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    encoder = deep.ready(lambda text: print(text, flush=True))
    (out / "deep_encoder.safetensors").write_bytes(encoder_file(encoder))
    with np.load(deep.WORD_MODEL, allow_pickle=False) as z:
        (out / "he_trigrams.bin").write_bytes(words_file({k: z[k] for k in z.files}))
    for p in sorted(out.iterdir()):
        print(f"{p.name}: {p.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
