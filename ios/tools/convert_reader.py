"""Convert Auto-AVSR's own English reader (the parts after the visual
encoder) to Core ML, for English mode: it reads English from the first
recording, before the person's own model has anything to learn from.

Run from the repository root:  python ios/tools/convert_reader.py OUT_DIR
Writes, next to the encoder that convert_encoder.py makes:
- OUT_DIR/LipDecoder.mlpackage: inputs "memory" (1, T, 768), the encoder's
  features, and "tokens" (1, L) int32, the tokens so far (the first is
  <sos>); output "logp" (1, 5049), the log-probabilities of the next token.
- OUT_DIR/LipCTC.mlpackage: input "memory" (1, T, 768); output "ids" (1, T)
  int32, the CTC head's best token per frame (0 is blank).
- OUT_DIR/en_units.txt: the tokens (SentencePiece pieces), one per line,
  token 1 first; 0 is <blank> and 5048 is <sos>/<eos>.
Weights in float16. The weights are the encoder's (non-commercial use only).
"""
import shutil
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from silentspeak.engine import ASSETS, MAX_FRAMES, MIN_FRAMES, LipReader  # noqa: E402

from espnet.nets.pytorch_backend.transformer import attention  # noqa: E402
import os
PRECISION = ct.precision.FLOAT16 if os.environ.get("NORMS") != "32" else ct.transform.FP16ComputePrecision(op_selector=lambda op: op.op_type != "layer_norm")


MAX_TOKENS = 128


def _forward_attention(self, value, scores, mask, rtn_attn=False):
    """The authors' masked attention, with a fixed fill for masked scores
    (theirs asks NumPy for the dtype's minimum, which cannot be exported);
    -1e4 also stays finite in float16."""
    n_batch = value.size(0)
    if mask is not None:
        mask = mask.unsqueeze(1).eq(0)
        scores = scores.masked_fill(mask, -1e4)
        attn = torch.softmax(scores, dim=-1).masked_fill(mask, 0.0)
    else:
        attn = torch.softmax(scores, dim=-1)
    x = torch.matmul(attn, value).transpose(1, 2).contiguous().view(n_batch, -1, self.h * self.d_k)
    return (self.linear_out(x), attn) if rtn_attn else self.linear_out(x)


attention.MultiHeadedAttention.forward_attention = _forward_attention


class Step(torch.nn.Module):
    """One step of the attention decoder, without a cache: the whole prefix
    is run each time (sentences are short)."""

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, memory, tokens):
        n = tokens.shape[1]
        mask = torch.tril(torch.ones(n, n, dtype=torch.bool)).unsqueeze(0)
        logp, _ = self.decoder.forward_one_step(tokens.long(), mask, memory)
        return logp


class Best(torch.nn.Module):
    def __init__(self, ctc):
        super().__init__()
        self.lo = ctc.ctc_lo

    def forward(self, memory):
        return self.lo(memory).argmax(-1).to(torch.int32)


def greedy(step, memory, eos, limit):
    ys = [eos]
    with torch.no_grad():
        for _ in range(limit):
            nxt = int(step(memory, torch.tensor([ys], dtype=torch.int32)).argmax(-1))
            if nxt == eos:
                break
            ys.append(nxt)
    return ys[1:]


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reader = LipReader(beam_size=1)
    model = reader.model
    eos = len(reader.tokens) - 1
    step, best = Step(model.decoder).eval(), Best(model.ctc).eval()

    torch.manual_seed(0)
    mem = torch.randn(1, 75, 768)
    toks = torch.tensor([[eos, 10, 20, 30]], dtype=torch.int32)
    dec_prog = torch.export.export(step, (mem, toks), dynamic_shapes={
        "memory": {1: torch.export.Dim.AUTO}, "tokens": {1: torch.export.Dim.AUTO}}).run_decompositions({})
    ctc_prog = torch.export.export(best, (mem,), dynamic_shapes={"memory": {1: torch.export.Dim.AUTO}}).run_decompositions({})
    with torch.no_grad():                      # the exported programs must match the model
        for t, n in ((MIN_FRAMES, 1), (50, 7), (200, 30)):
            m = torch.randn(1, t, 768)
            y = torch.tensor([[eos] + list(range(5, 5 + n - 1))], dtype=torch.int32)
            diff = float((dec_prog.module()(m, y) - step(m, y)).abs().max())
            if diff > 1e-3:
                sys.exit(f"decoder export differs from the model at T={t}, L={n}: {diff}")
            if not torch.equal(ctc_prog.module()(m), best(m)):
                sys.exit(f"CTC export differs from the model at T={t}")

    decoder = ct.convert(
        dec_prog,
        inputs=[ct.TensorType(name="memory", shape=(1, ct.RangeDim(MIN_FRAMES, MAX_FRAMES, default=75), 768), dtype=np.float32),
                ct.TensorType(name="tokens", shape=(1, ct.RangeDim(1, MAX_TOKENS, default=4)), dtype=np.int32)],
        outputs=[ct.TensorType(name="logp")],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=PRECISION,
    )
    decoder.short_description = "Auto-AVSR attention decoder (LRS3, English): next-token log-probabilities. Non-commercial use only."
    decoder.save(str(out / "LipDecoder.mlpackage"))
    ctc = ct.convert(
        ctc_prog,
        inputs=[ct.TensorType(name="memory", shape=(1, ct.RangeDim(MIN_FRAMES, MAX_FRAMES, default=75), 768), dtype=np.float32)],
        outputs=[ct.TensorType(name="ids")],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=PRECISION,
    )
    ctc.short_description = "Auto-AVSR CTC head (LRS3, English): best token per frame. Non-commercial use only."
    ctc.save(str(out / "LipCTC.mlpackage"))
    shutil.copy(ASSETS / "unigram5000_units.txt", out / "en_units.txt")
    print("saved", out / "LipDecoder.mlpackage", out / "LipCTC.mlpackage", out / "en_units.txt")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: convert_reader.py OUT_DIR")
    main(sys.argv[1])
