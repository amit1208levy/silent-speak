"""Runs whisperkittools' model generation (whisperkit-generate-model, same
arguments) but keeps each part as an .mlpackage instead of compiling it and
deleting the package, so that quantize_whisper.py can store its weights in 8
bits before it is compiled.

It also runs everything on the CPU. On its own the tool picks the GPU (MPS)
for PyTorch and the Neural Engine for Core ML, but a GitHub macOS runner is a
virtual machine with no Neural Engine and a slow virtual GPU: there the audio
encoder took anywhere from 20 minutes to more than two hours.
"""
import os
import sys

# Read by whisperkittools' tests when they are imported, below.
os.environ["TEST_DEV"] = "cpu"

import coremltools as ct  # noqa: E402
import argmaxtools.test_utils as test_utils  # noqa: E402

# Read when each part is saved: no compile, and so the package is kept.
test_utils.TEST_COMPILE_COREML = False
# Read when each part is loaded and tested.
test_utils.TEST_COMPUTE_UNIT = ct.ComputeUnit.CPU_ONLY

from scripts.generate_model import cli  # noqa: E402  (whisperkittools)

if __name__ == "__main__":
    sys.exit(cli())
