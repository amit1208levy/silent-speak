"""Patch a copy of mlx-swift so its CPU-only Linux build compiles.

mlx-swift 0.33.1 leaves MLXFast.swift (and the C file behind it) out of the
CPU-only Linux build, but MLXNN still uses MLXFast, so MLXNN does not
compile there. Linux is only used to run LipKit's tests; the iPhone build
uses the package unchanged. Usage: python3 patch_mlx_linux.py PATH/Package.swift
"""
import sys

path = sys.argv[1]
text = open(path, encoding="utf-8").read()
mark = "// Linux without CUDA (CPU only)"
if mark not in text:
    sys.exit("mlx-swift layout changed: check whether this patch is still needed")
head, tail = text.split(mark, 1)
fixes = [
    ('                "mlx-c/mlx/c/fast.cpp",  // Exclude on Linux - calls metal_kernel unconditionally\n', ""),
    ('            "MLXFast.swift",\n            "MLXFastKernel.swift",\n', '            "MLXFastKernel.swift",\n'),
]
for old, new in fixes:
    if old not in tail:
        sys.exit("mlx-swift layout changed: check whether this patch is still needed")
    tail = tail.replace(old, new, 1)
open(path, "w", encoding="utf-8").write(head + mark + tail)
print("patched", path)
