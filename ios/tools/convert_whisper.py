"""Runs whisperkittools' model generation (whisperkit-generate-model, same
arguments) but keeps each part as an .mlpackage instead of compiling it and
deleting the package, so that quantize_whisper.py can store its weights in 8
bits before it is compiled.
"""
import sys

import argmaxtools.test_utils as test_utils

# Read when each part is saved: no compile, and so the package is kept.
test_utils.TEST_COMPILE_COREML = False

from scripts.generate_model import cli  # noqa: E402  (whisperkittools)

if __name__ == "__main__":
    sys.exit(cli())
