# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare nibble and byte lookups for BF16 FP4 checkpoint decompression.

Run from a checkout installed with pip install -e .:
    python benchmarks/benchmark_fp4_unpack.py --device cpu --threads 2
    python benchmarks/benchmark_fp4_unpack.py --device cuda --shape 6144 7168

Shapes are unpacked (rows, columns). Timings include table conversion and
device transfer, but exclude input generation, correctness checks and file I/O.
CUDA peak bytes include the output and exclude allocations live before the call.
"""

import argparse
import json
import platform
import statistics
import time
from importlib.metadata import version
from unittest.mock import patch

import torch
from compressed_tensors.compressors.mxfp4.base import MXFP4PackedCompressor
from compressed_tensors.compressors.nvfp4 import base, helpers
from compressed_tensors.quantization import preset_name_to_scheme


_MAGNITUDES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_FORMATS = {
    "MXFP4": MXFP4PackedCompressor,
    "NVFP4": base.NVFP4PackedCompressor,
}


def unpack_nibbles(a, m, n, dtype=torch.bfloat16):
    """Reference from compressed-tensors c5128863, before the byte lookup."""
    assert a.dtype == torch.uint8
    flat = a.flatten()
    high = (flat & 0xF0) >> 4
    low = flat & 0x0F
    combined = torch.stack((low, high), dim=1).flatten()
    signs = (combined & 8).bool()
    indices = (combined & 7).long()
    magnitudes = _MAGNITUDES.to(a.device)
    values = magnitudes[indices] * torch.where(signs, -1.0, 1.0)
    return values.reshape(m, n).to(dtype=dtype)


def cases(rows, cols, device, generator):
    # Generate identical bytes on CPU for both devices and all three cases.
    packed = torch.randint(
        256, (rows, cols // 2), generator=generator, dtype=torch.uint8
    ).to(device)
    yield "unpack", lambda: base.unpack_fp4_from_uint8(packed, rows, cols)

    for name, compressor in _FORMATS.items():
        scheme = preset_name_to_scheme(name + "A16", ["Linear"])
        shape = (rows, cols // scheme.weights.group_size)
        scale = torch.randint(1, 6, shape, generator=generator).float() / 16
        state = {
            "weight_packed": packed,
            "weight_scale": compressor._compress_scale(scale, scheme.weights).to(
                device
            ),
        }
        if name == "NVFP4":
            state["weight_global_scale"] = torch.tensor([2.0], device=device)

        def decompress(cls=compressor, sd=state, config=scheme):
            return cls.decompress(sd, config)["weight"]

        yield name, decompress


def compare(run, args):
    # Both compressors resolve this same symbol. Patch outside the timed region.
    variants = [("nibble", unpack_nibbles), ("byte", base.unpack_fp4_from_uint8)]
    with patch.object(base, "unpack_fp4_from_uint8", unpack_nibbles):
        expected = run()
    actual = run()
    if (
        actual.dtype != torch.bfloat16
        or actual.device.type != args.device
        or expected.shape != actual.shape
        or not torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))
    ):
        raise ValueError("FP4 results differ or have the wrong dtype or device")
    del actual, expected

    samples = {name: [] for name, _ in variants}
    peaks = {}
    gpu = args.device == "cuda"
    for step in range(-args.warmup, args.runs):
        order = variants if step % 2 == 0 else reversed(variants)
        for name, unpack in order:
            with patch.object(base, "unpack_fp4_from_uint8", unpack):
                if gpu:
                    torch.accelerator.synchronize()
                    torch.accelerator.reset_peak_memory_stats()
                    start_bytes = torch.accelerator.memory_allocated()
                start = time.perf_counter_ns()
                output = run()
                if gpu:
                    torch.accelerator.synchronize()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if step >= 0:
                    samples[name].append(elapsed)
                    if gpu:
                        peak = torch.accelerator.max_memory_allocated() - start_bytes
                        peaks[name] = max(peak, peaks.get(name, 0))
                del output

    medians = {k: statistics.median(v) for k, v in samples.items()}
    return {
        "median_ms": medians,
        "speedup": medians["nibble"] / medians["byte"],
        "cuda_peak_allocated_bytes_above_start": peaks or None,
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument(
        "--shape", type=int, nargs=2, action="append", metavar=("M", "N")
    )
    args = parser.parse_args()
    if not hasattr(helpers, "_FP4_PAIRS"):
        parser.error("Install this checkout with pip install -e . before benchmarking")
    if args.threads < 1 or args.runs < 1 or args.warmup < 0:
        parser.error("threads and runs must be positive, warmup must be nonnegative")
    shapes = args.shape or [(3072, 3584), (6144, 7168)]
    if any(m <= 0 or n <= 0 or n % 32 for m, n in shapes):
        parser.error("expected positive dimensions and columns divisible by 32")
    hardware = platform.processor() or platform.machine()
    if args.device == "cuda":
        accelerator = torch.accelerator.current_accelerator(check_available=True)
        if accelerator is None or accelerator.type != "cuda":
            parser.error("CUDA requested but unavailable")
        hardware = torch.get_device_module("cuda").get_device_name()

    torch.set_num_threads(args.threads)
    results = []
    for rows, cols in shapes:
        generator = torch.Generator().manual_seed(args.seed)
        for label, run in cases(rows, cols, args.device, generator):
            results.append({"shape": [rows, cols], "case": label, **compare(run, args)})
    report = {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "compressed_tensors": version("compressed-tensors"),
        "python": platform.python_version(),
        "hardware": hardware,
        "options": vars(args),
        "results": results,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
