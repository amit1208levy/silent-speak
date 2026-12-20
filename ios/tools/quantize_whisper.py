"""Stores a converted Whisper part's weights in 8 bits (per channel), which
halves its size in the app with next to no change in what it transcribes.

    python quantize_whisper.py IN.mlpackage OUT.mlpackage
"""
import sys

import coremltools as ct
import coremltools.optimize.coreml as cto


def main(src: str, dst: str) -> None:
    model = ct.models.MLModel(src, skip_model_load=True)
    config = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", weight_threshold=2048)
    )
    cto.linear_quantize_weights(model, config).save(dst)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
