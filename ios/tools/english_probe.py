"""Temporary: memory, chips and 16-bit sums on a Mac, for the English reader.   usage: english_probe.py DIR [part unit]"""
import subprocess
import sys
import time

import numpy as np


def run(at: str, part: str, unit: str) -> None:
    import coremltools as ct
    u = {"cpu": ct.ComputeUnit.CPU_ONLY, "all": ct.ComputeUnit.ALL, "none": None}[unit]
    if u is None:
        return
    t = time.perf_counter()
    m = ct.models.MLModel(f"{at}/{part}.mlpackage", compute_units=u)
    loaded = time.perf_counter() - t
    x = np.zeros((1, 1, 250, 88, 88), np.float32) if part == "LipEncoder" else np.zeros((1, 250, 768), np.float32)
    for n in range(3):
        t = time.perf_counter()
        if part == "LipEncoder":
            m.predict({"mouth": x + n})
        else:
            m.predict({"memory": x + n, "tokens": np.full((1, 8 + n), 5048, np.int32)})
        print(part, unit, f"load {loaded:.1f}s, read {n}: {time.perf_counter() - t:.2f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        run(*sys.argv[1:])
        sys.exit()
    at = sys.argv[1]
    for part, unit in (("LipEncoder", "none"), ("LipEncoder", "cpu"), ("LipEncoder", "all"), ("LipDecoder", "cpu"), ("LipDecoder", "all")):
        r = subprocess.run(["/usr/bin/time", "-l", sys.executable, __file__, at, part, unit], capture_output=True, text=True)
        print(r.stdout.strip())
        print(part, unit, [" ".join(x.split()) for x in r.stderr.split("\n") if "footprint" in x or "maximum resident" in x], flush=True)

    import coremltools as ct
    from coremltools.models.compute_device import MLComputeDevice
    print("chips Core ML has here:", [type(d).__name__ for d in MLComputeDevice.get_all_compute_devices()])
    from coremltools.models.compute_plan import MLComputePlan
    from collections import Counter
    for part in ("LipEncoder", "LipDecoder"):
        compiled = ct.models.utils.compile_model(f"{at}/{part}.mlpackage", f"/tmp/{part}.mlmodelc")
        for unit in (ct.ComputeUnit.ALL, ct.ComputeUnit.CPU_AND_GPU):
            plan = MLComputePlan.load_from_path(compiled, compute_units=unit)
            c, could = Counter(), Counter()
            for op in plan.model_structure.program.functions["main"].block.operations:
                use = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if use is not None:
                    c[type(use.preferred_compute_device).__name__] += 1
                    could[tuple(sorted(type(d).__name__ for d in use.supported_compute_devices))] += 1
            print(part, unit, "runs on", dict(c), "could run on", dict(could), flush=True)

    import torch
    print("MPS", torch.backends.mps.is_available())
    torch.manual_seed(0)
    x = torch.randn(1, 4, 768)
    x[0, 1, 7], x[0, 2, 7], x[0, 3, 7] = 200, 1300, 2560
    n = torch.nn.LayerNorm(768, eps=1e-12)
    right = n(x)[0].detach()
    for name, kind in (("16 bits", torch.float16), ("32 bits", torch.float32)):
        try:
            y = n.to("mps", kind)(x.to("mps", kind))[0].float().cpu().detach()
            print("a layer norm on the graphics chip,", name, "largest 3, 200, 1300, 2560:",
                  [round(float(torch.nn.functional.cosine_similarity(a, b, 0)), 4) for a, b in zip(y, right)],
                  "size of the result", [round(float(a.abs().max()), 2) for a in y], "right", [round(float(b.abs().max()), 2) for b in right])
            v = x.to("mps", kind).var(-1, unbiased=False).float().cpu()[0].tolist()
            print("   its variance", [round(a, 2) for a in v], "right", [round(a, 2) for a in x.var(-1, unbiased=False)[0].tolist()])
        except Exception as e:
            print(name, type(e).__name__, str(e)[:200])
