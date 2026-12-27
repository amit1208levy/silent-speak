"""What the lip encoder and English's ready reader are tried with (EnglishTests).

Run from the repository root:
    PYTHONPATH=.:ios/tools python ios/LipKit/tools/make_english_fixture.py
        Fixtures/english.safetensors, for the app's own files: a clip of grey
        squares, no one's mouth, that reads as a sentence, what PyTorch reads
        in it, and the encoder's numbers for some of the frames. It needs the
        visual model's weights (1 GB, downloaded once) and two minutes.
    PYTHONPATH=.:ios/tools python ios/LipKit/tools/make_english_fixture.py tiny
        A tiny encoder and reader in files like the app's, for any computer,
        and what PyTorch computes with them.
"""
import argparse
import json
import sys

import numpy as np
import torch

import lip_files                                               # first: it puts third_party on the path
from espnet.nets.pytorch_backend.backbones.modules.resnet import BasicBlock
from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
from make_fixtures import OUT, save
from silentspeak import phone
from silentspeak.engine import ASSETS, LipReader, to_tensor


def make(said="this is a test of the lip reader", frames=40, squares=12, steps=150):
    """A clip that English's ready reader reads as a sentence, with no one in
    it: grey squares, found by following the network's own gradient. With what
    PyTorch reads in it, and the encoder's numbers for some of its frames."""
    reader = LipReader(beam_size=1)
    model, eos = reader.model.requires_grad_(False), len(reader.tokens) - 1
    number, ids = {t: i for i, t in enumerate(reader.tokens)}, []
    for word in said.upper().split():
        word = "\u2581" + word
        while word:                                            # the longest piece first
            n = next(n for n in range(len(word), 0, -1) if word[:n] in number)
            ids.append(number[word[:n]])
            word = word[n:]
    up = 96 // squares

    def large(z):
        return z.repeat_interleave(up, 1).repeat_interleave(up, 2)

    torch.manual_seed(0)
    z = (0.42 + 0.05 * torch.randn(frames, squares, squares)).requires_grad_(True)
    adam = torch.optim.Adam([z], lr=0.02)
    before, after = torch.tensor([[eos] + ids]), torch.tensor(ids + [eos])
    mask = torch.tril(torch.ones(len(after), len(after), dtype=torch.bool))[None]
    for _ in range(steps):
        x = z + ((z * 255).round() / 255 - z).detach()         # what is left after rounding to bytes
        memory = model.encoder(((large(x)[:, 4:92, 4:92] - 0.421) / 0.165)[None, None], None)[0]
        decoder = torch.nn.functional.cross_entropy(model.decoder(before, mask, memory, None)[0][0], after)
        ctc = torch.nn.functional.ctc_loss(model.ctc.ctc_lo(memory).log_softmax(-1).transpose(0, 1), torch.tensor([ids]),
                                           torch.tensor([frames]), torch.tensor([len(ids)]), reduction="sum") / len(ids)
        adam.zero_grad()
        (decoder + ctc / 2).backward()
        adam.step()
        with torch.no_grad():
            z.clamp_(0, 1)
    grey = (z.detach() * 255).round().byte()
    with torch.no_grad():
        memory = model.encoder(to_tensor(large(grey).numpy()).unsqueeze(1), None)[0]
        reads = [eos]
        while len(reads) < 40:
            n = len(reads)
            nxt = int(model.decoder(torch.tensor([reads]), torch.tril(torch.ones(n, n, dtype=torch.bool))[None], memory, None)[0][0, -1].argmax())
            if nxt == eos:
                break
            reads.append(nxt)
        best = model.ctc.ctc_lo(memory).argmax(-1)[0].tolist()
    assert reads[1:] == ids and [b for a, b in zip([0] + best, best) if b != a and b] == ids, "both heads must read the sentence"
    some = list(range(0, frames, 8))
    save(OUT / "english.safetensors", {"squares": grey.numpy(), "features": memory[0, some].numpy().astype(np.float32)},
         {"said": said, "frames": some})


@torch.no_grad()
def tiny(seed=0, width=32, outputs=24):
    conf = json.loads((ASSETS / "model.json").read_text())[2] | {
        "adim": width, "aheads": 4, "eunits": 48, "elayers": 2, "dunits": 48, "dlayers": 2, "cnn_module_kernel": 7}
    torch.manual_seed(seed)
    nn, model = torch.nn, E2E(outputs, argparse.Namespace(**conf))
    # The image layers with few channels, each block as in the real ones.
    encoder, first, trunk = model.encoder, model.encoder.frontend.frontend3D, model.encoder.frontend.trunk
    first[0], first[1] = nn.Conv3d(1, 4, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False), nn.BatchNorm3d(4)
    trunk.inplanes = 4
    for k, planes in enumerate((4, 6, 8, 16)):
        setattr(trunk, f"layer{k + 1}", trunk._make_layer(BasicBlock, planes, 2, stride=1 if k == 0 else 2))
    encoder.embed[0] = nn.Linear(16, width)
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            for x, low, high in ((m.weight, 0.7, 1.3), (m.bias, -0.2, 0.2), (m.running_mean, -0.2, 0.2), (m.running_var, 0.5, 1.5)):
                nn.init.uniform_(x, low, high)
        if isinstance(m, nn.Linear) and m.in_features == m.out_features:
            m.weight *= 2                                      # attention that chooses
    model.eval()
    mouth = phone._nobodys_mouth(8)
    first[0].weight -= first[0].weight.mean(2, keepdim=True)   # sees what moves, so that frames look different
    moved = first[0](to_tensor(mouth).unsqueeze(1)).transpose(0, 1).flatten(1)
    first[1].running_mean.copy_(moved.mean(1))
    first[1].running_var.copy_(moved.var(1) / 9)
    seen = encoder.frontend(to_tensor(mouth).unsqueeze(1))[0]
    encoder.embed[0].weight *= 0.5 / seen.std(0)
    encoder.embed[0].bias.copy_(-encoder.embed[0].weight @ seen.mean(0))
    order = [*range(8), *range(6, 0, -1), *range(0, 8, 2), *[5] * 4, *range(8), *range(7, -1, -3), *range(1, 8)]     # over 32
    lips = lambda frames: encoder(to_tensor(mouth[frames]).unsqueeze(1), None)[0][0]
    clip, other = lips(order), lips(order[20:32])
    end, sure = outputs - 1, lambda x: x.topk(2).values @ torch.tensor([1.0, -1.0]) > 0.2      # also in 16 bits

    def next_(lips, tokens):
        n = len(tokens)
        return model.decoder(torch.tensor([tokens]), torch.ones(n, n, dtype=torch.bool).tril()[None], lips[None], None)[0][0]

    said = [lip_files.likeliest(model, x, most=8) for x in (clip, other)]
    for x, s in zip((clip, other), said):
        if not 3 <= len(s) <= 7 or len(set(s)) < len(s) - 1 or min(s) < 2 or not sure(next_(x, [end] + s)).all():
            raise ValueError("nothing to compare, or a decoder that is stuck")
    units = ["<unk>"] + ["\u2581" + c for c in "abcdefghijk"] + list("lmnopqrstu")
    assert len(units) == outputs - 2
    path, ctc = [end, 3, 3, 14, 2, 21, 9, 5, 5, 5, 17, 11], model.ctc.ctc_lo(clip)
    (OUT / "tiny_encoder.safetensors").write_bytes(lip_files.encoder_file(encoder, mouth))
    (OUT / "tiny_reader.safetensors").write_bytes(
        lip_files.reader_file(model, "".join(f"{u} {i + 1}\n" for i, u in enumerate(units)), other))
    save(OUT / "tiny.safetensors", {
        "features": clip.numpy(), "next": next_(clip, path).numpy(),
        "best": torch.where(sure(ctc), ctc.argmax(-1), -1).numpy().astype(np.int32)},
        {"order": order, "path": path, "read": lip_files.words([(["<blank>"] + units)[i] for i in said[0]])})


if __name__ == "__main__":
    if sys.argv[1:] == ["tiny"]:
        for seed in range(1000):
            try:
                tiny(seed)
            except ValueError:
                continue
            print("made with seed", seed)
            break
    else:
        make()
