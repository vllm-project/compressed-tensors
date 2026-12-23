# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Measure MoE router mapping and pruner initialization on a small CPU checkpoint.

The fixture has three projections per expert but only 2x2 expert weights, so it
measures checkpoint metadata handling, not full-model conversion or inference.
Checkpoint creation and one warmup are excluded from the timings.

Run the same command on each revision, using TMPDIR to choose the scratch disk:
    python benchmarks/benchmark_moe_router_map.py --layers 61 --experts 256
"""

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch
from compressed_tensors.entrypoints.convert.converters import MagnitudeExpertPruner
from compressed_tensors.utils.moe import build_expert_to_router_map
from loguru import logger
from safetensors.torch import save_file


def measure(fn, repeats):
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - start) * 1e3)
        del result
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, default=61)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.layers, args.experts, args.repeats) < 1:
        parser.error("layers, experts and repeats must be positive")
    torch.set_num_threads(1)
    logger.disable("compressed_tensors")
    routers = [f"model.layers.{layer}.mlp.gate.weight" for layer in range(args.layers)]
    experts = [
        f"model.layers.{layer}.mlp.experts.{expert}.{projection}.weight"
        for layer in range(args.layers)
        for expert in range(args.experts)
        for projection in ("gate_proj", "up_proj", "down_proj")
    ]
    expected = {
        name: f"model.layers.{name.split('.')[2]}.mlp.gate.weight" for name in experts
    }
    assert build_expert_to_router_map(experts, routers) == expected
    results = {**vars(args), "num_expert_tensors": len(experts)}
    results["mapping"] = measure(
        lambda: build_expert_to_router_map(experts, routers), args.repeats
    )

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        tensors = {name: torch.ones(2, 2) for name in experts}
        tensors.update(
            {
                name: torch.arange(args.experts).float().reshape(-1, 1)
                for name in routers
            }
        )
        save_file(tensors, path / "model.safetensors")
        (path / "config.json").write_text(
            json.dumps({"num_local_experts": args.experts}), encoding="utf-8"
        )
        del tensors

        def initialize():
            return MagnitudeExpertPruner.from_pretrained(
                path,
                router_pattern=r"\.gate\.weight$",
                expert_pattern=r"\.experts\.",
                sparsity=0.5,
            )

        assert initialize().expert_to_router == expected
        results["from_pretrained"] = measure(initialize, args.repeats)

    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
