# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from compressed_tensors.quantization.quant_args import (
    QuantizationArgs,
    QuantizationType,
)
from compressed_tensors.quantization.utils import dequantize_lut_b, quantize_lut_b


__all__ = [
    "codebook_dequantize",
    "codebook_quantize",
    "fake_codebook_quantize",
]


def _validate_codebook_args(args: QuantizationArgs) -> None:
    if args.type != QuantizationType.CODEBOOK:
        raise ValueError(
            "Codebook quantization requires args.type='codebook', " f"got {args.type}"
        )


@torch.no_grad()
def codebook_quantize(
    weight: torch.Tensor,
    codebooks: torch.Tensor,
    scales: torch.Tensor,
    args: QuantizationArgs,
) -> torch.Tensor:
    """Quantize ``weight`` using precomputed codebooks and scales."""
    _validate_codebook_args(args)
    return quantize_lut_b(weight, args, codebooks, scales)


@torch.no_grad()
def codebook_dequantize(
    packed: torch.Tensor,
    codebooks: torch.Tensor,
    scales: torch.Tensor | None,
    args: QuantizationArgs,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize packed codebook indices to a dense weight tensor."""
    _validate_codebook_args(args)
    return dequantize_lut_b(
        packed,
        codebooks,
        args,
        scales,
        dtype=dtype,
    )


@torch.no_grad()
def fake_codebook_quantize(
    weight: torch.Tensor,
    codebooks: torch.Tensor,
    scales: torch.Tensor,
    args: QuantizationArgs,
) -> torch.Tensor:
    """Fake-quantize using precomputed codebooks and scales."""
    packed = codebook_quantize(weight, codebooks, scales, args)
    return codebook_dequantize(
        packed,
        codebooks,
        scales,
        args,
        dtype=weight.dtype,
    )
