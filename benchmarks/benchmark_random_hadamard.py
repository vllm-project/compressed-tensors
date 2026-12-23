# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Benchmark random Hadamard construction, including file reads and transfers.

Run this script with each revision's package on PYTHONPATH, for example:
    python benchmarks/benchmark_random_hadamard.py --device cuda --sizes 4096 14336

Latency is synchronized wall time after warmup. Accelerator peak allocation is
measured separately and includes the returned dense matrix. This does not time
applying the matrix to a model or running inference.
"""

import argparse
import json
import statistics
import time

import torch
from compressed_tensors.transform.utils.hadamard import random_hadamard_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32", "float64"],
        default="float64",
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=[4096, 14336])
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    backend = torch.get_device_module(device)
    generator = torch.Generator()

    def synchronize():
        if device.type != "cpu":
            backend.synchronize(device)

    for size in args.sizes:
        generator.manual_seed(42)
        warmup = random_hadamard_matrix(size, dtype, device, generator)
        synchronize()
        del warmup
        times = []
        for _ in range(args.repeats):
            generator.manual_seed(42)
            synchronize()
            start = time.perf_counter()
            matrix = random_hadamard_matrix(size, dtype, device, generator)
            synchronize()
            times.append((time.perf_counter() - start) * 1e3)
            del matrix

        result = {
            "device": str(device),
            "dtype": args.dtype,
            "size": size,
            "median_ms": statistics.median(times),
            "samples_ms": times,
        }
        if device.type != "cpu":
            baseline = backend.memory_allocated(device)
            backend.reset_peak_memory_stats(device)
            matrix = random_hadamard_matrix(size, dtype, device, generator)
            synchronize()
            result["peak_allocated_bytes"] = (
                backend.max_memory_allocated(device) - baseline
            )
            result["output_bytes"] = matrix.nbytes
            del matrix
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
