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
    args: QuantizationArgs,
    codebooks: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    *,
    importance: torch.Tensor | None = None,
    scale_fit_iterations: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize weights into packed codebook indices and their codebook scales."""
    _validate_codebook_args(args)
    return quantize_lut_b(
        weight,
        args,
        codebooks,
        scales,
        importance=importance,
        scale_fit_iterations=scale_fit_iterations,
    )


@torch.no_grad()
def codebook_dequantize(
    packed: torch.Tensor,
    codebooks: torch.Tensor,
    args: QuantizationArgs,
    scales: torch.Tensor | None = None,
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
    args: QuantizationArgs,
    codebooks: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    *,
    importance: torch.Tensor | None = None,
    scale_fit_iterations: int | None = None,
) -> torch.Tensor:
    """Codebook-quantize and dequantize weights, preserving the input dtype."""
    packed, fitted_codebooks, fitted_scales = codebook_quantize(
        weight,
        args,
        codebooks,
        scales,
        importance=importance,
        scale_fit_iterations=scale_fit_iterations,
    )
    return codebook_dequantize(
        packed,
        fitted_codebooks,
        args,
        fitted_scales,
        dtype=weight.dtype,
    )
