"""The clip that English's ready reader is tried with on a Mac (EnglishTests):
grey squares, no one's mouth, that read as a sentence.

Run from the repository root:
    PYTHONPATH=. python ios/LipKit/tools/make_english_fixture.py
It needs the visual model's weights (1 GB, downloaded once) and two minutes,
and writes Fixtures/english.safetensors: the squares, what PyTorch reads in
them, and the encoder's numbers for some of the frames.
"""
import numpy as np
import torch

from make_fixtures import OUT, save
from silentspeak.engine import LipReader, to_tensor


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


if __name__ == "__main__":
    make()
