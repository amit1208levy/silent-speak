"""Convert the visual encoder (Auto-AVSR, LRS3 visual model) to Core ML.

Run from the repository root:  python ios/tools/convert_encoder.py OUT_DIR
Writes OUT_DIR/LipEncoder.mlpackage: input "mouth" (1, 1, T, 88, 88) float,
the normalised mouth crops (see MouthCrop.encoderInput); output "features"
(1, T, 768). T is 8 to 500 frames at 25 per second. Weights in float16.
On a Mac, EnglishTests (LipKit) compares what comes out with PyTorch.

The weights are downloaded from the authors' Hugging Face space (about 1 GB)
and are for non-commercial use only.
"""
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from silentspeak.engine import MAX_FRAMES, MIN_FRAMES, LipReader  # noqa: E402


# 16 bits, but for the layer norms: some of what goes into them is over 256,
# up to 2,500, and its square does not fit in 16 bits (65,504 at most).
PRECISION = ct.transform.FP16ComputePrecision(op_selector=lambda op: op.op_type != "layer_norm")


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, mouth):
        features, _ = self.model.encoder(mouth, None)
        return features


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reader = LipReader(beam_size=1)
    enc = Encoder(reader.model).eval()
    example = torch.randn(1, 1, 75, 88, 88)
    program = torch.export.export(enc, (example,), dynamic_shapes={"mouth": {2: torch.export.Dim.AUTO}})
    program = program.run_decompositions({})
    with torch.no_grad():
        for n in (MIN_FRAMES, 50, 200):        # the exported program must match the model
            x = torch.randn(1, 1, n, 88, 88)
            diff = float((program.module()(x) - enc(x)).abs().max())
            if diff > 1e-4:
                sys.exit(f"export differs from the model at T={n}: {diff}")
    model = ct.convert(
        program,
        inputs=[ct.TensorType(name="mouth", shape=(1, 1, ct.RangeDim(MIN_FRAMES, MAX_FRAMES, default=75), 88, 88),
                              dtype=np.float32)],
        outputs=[ct.TensorType(name="features")],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=PRECISION,
    )
    model.short_description = "Auto-AVSR visual encoder (LRS3): mouth crops to 768 features per frame. Non-commercial use only."
    model.save(str(out / "LipEncoder.mlpackage"))
    print("saved", out / "LipEncoder.mlpackage")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: convert_encoder.py OUT_DIR")
    main(sys.argv[1])
