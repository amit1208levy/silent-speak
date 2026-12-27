"""The published English lip reader (Auto-AVSR, LRS3 visual model) as files for
the iPhone app: numbers only, in 16 bits, that LipKit computes with.

Run from the repository root:  python ios/tools/lip_files.py OUT_DIR
Writes
- OUT_DIR/lip_encoder.safetensors: the visual encoder (MouthEncoder.swift).
  Mouth crops in, 768 numbers per frame out: what recordings in both
  languages are learned from.
- OUT_DIR/en_reader.safetensors: its own English reader after it, an attention
  decoder and a CTC head, with the pieces of words that they write
  (StockModel.swift). It reads English with no recordings of the person.
Each also holds something to try it on, and what PyTorch gets there: the phone
computes with a file only where it gets the same.

The weights are downloaded from the authors' Hugging Face space (about 1 GB)
and are for non-commercial use only.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from silentspeak import phone  # noqa: E402
from silentspeak.engine import ASSETS, LipReader, model_path, to_tensor  # noqa: E402

WEIGHTS = "e740cef369abeabd0ba2c18e37a0661342e1d94d432d6caa77755a11821d8fe3"
# Grey squares, no one's mouth, that read as a sentence (make_english_fixture.py).
SQUARES = ROOT / "ios" / "LipKit" / "Tests" / "LipKitTests" / "Fixtures" / "english.safetensors"


def opened(data: bytes) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The arrays and the notes of a safetensors file."""
    start = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:start])
    notes, types = header.pop("__metadata__", {}), {v: k for k, v in phone._TYPES.items()}
    return {k: np.frombuffer(data[start:][slice(*h["data_offsets"])], types[h["dtype"]]).reshape(h["shape"])
            for k, h in header.items()}, notes


@torch.no_grad()
def encoder_file(encoder: torch.nn.Module, mouth: np.ndarray) -> bytes:
    """The visual encoder, and what it gives for these mouth crops."""
    state = encoder.state_dict()
    arrays = {k: a for k, a in opened(phone.encoder_file(encoder))[0].items() if k.startswith("image.")}
    for name, w in state.items():
        if name.startswith("frontend.") or ".conv_module.norm." in name:
            continue                                           # the image layers, and batch norms, which are folded in
        layer, _, kind = name.rpartition(".")
        if layer.endswith("depthwise_conv"):
            weight, bias = phone._folded(state, layer, layer.replace("depthwise_conv", "norm"))
            arrays[name] = phone._half(weight.permute(0, 2, 1) if kind == "weight" else bias)
        else:
            arrays[name] = phone._half(w.flatten(1) if w.ndim == 3 else w)
    arrays["check.mouth"] = mouth
    arrays["check.features"] = encoder(to_tensor(mouth).unsqueeze(1), None)[0][0].numpy()
    return phone.safetensors(arrays, {"kind": "silent speak lip encoder", "format": "1"})


@torch.no_grad()
def likeliest(model: torch.nn.Module, lips: torch.Tensor, most: int = 40) -> list[int]:
    """What the decoder writes when it takes the likeliest token each time, until it says that the sentence ended."""
    end, written = model.decoder.output_layer.out_features - 1, []
    while len(written) < most:
        so_far = torch.tensor([[end] + written])
        n = so_far.shape[1]
        token = int(model.decoder(so_far, torch.ones(n, n, dtype=torch.bool).tril()[None], lips[None], None)[0][0, -1].argmax())
        if token == end:
            return written
        written.append(token)
    raise ValueError("the sentence does not end")


def words(tokens: list[str]) -> str:
    return "".join(tokens).replace("\u2581", " ").strip().lower()


def reader_file(model: torch.nn.Module, units: str, lips: torch.Tensor) -> bytes:
    """The English reader, and what it reads in these features of the encoder."""
    tokens = ["<blank>"] + [u.split()[0] for u in units.splitlines()] + ["<eos>"]
    arrays = {k: phone._half(w) for k, w in model.state_dict().items() if k.startswith(("decoder.", "ctc."))}
    arrays["check.features"] = lips.numpy()
    return phone.safetensors(arrays, {
        "kind": "silent speak English reader", "format": "1", "units": units,
        "heads": str(model.decoder.decoders[0].self_attn.h), "check": words([tokens[i] for i in likeliest(model, lips)])})


def main(out: Path) -> None:
    with open(model_path(), "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
            sys.exit("the downloaded weights are not the ones this was checked with")
    model = LipReader(beam_size=1).model
    out.mkdir(parents=True, exist_ok=True)
    (out / "lip_encoder.safetensors").write_bytes(encoder_file(model.encoder, phone._nobodys_mouth()))
    arrays, notes = opened(SQUARES.read_bytes())
    squares = arrays["squares"]
    grey = squares.repeat(96 // squares.shape[1], 1).repeat(96 // squares.shape[2], 2)
    with torch.no_grad():
        lips = model.encoder(to_tensor(grey).unsqueeze(1), None)[0][0]
    file = reader_file(model, (ASSETS / "unigram5000_units.txt").read_text(), lips)
    if opened(file)[1]["check"] != json.loads(notes["said"]):
        sys.exit("the squares do not read as they did")
    (out / "en_reader.safetensors").write_bytes(file)
    for p in sorted(out.iterdir()):
        print(f"{p.name}: {p.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: lip_files.py OUT_DIR")
    main(Path(sys.argv[1]))
