# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from compressed_tensors.compressors.base import BaseCompressor
from compressed_tensors.config import CompressionFormat
from compressed_tensors.quantization import (
    QuantizationScheme,
    calculate_codebook,
    codebook_dequantize,
    codebook_quantize,
)
from compressed_tensors.quantization.utils import (
    is_lut_b_quantization,
)
from compressed_tensors.utils import TensorStateDict


__all__ = ["LutBCompressor"]


@BaseCompressor.register(name=CompressionFormat.lut_b.value)
class LutBCompressor(BaseCompressor):
    """Compressor for the canonical LUT-B checkpoint representation."""

    @classmethod
    def compression_param_names(cls, scheme: QuantizationScheme) -> tuple[str]:
        return ("weight_packed", "weight_codebook", "weight_scale")

    @classmethod
    def compress(
        cls,
        state_dict: TensorStateDict,
        scheme: QuantizationScheme,
    ) -> TensorStateDict:
        """Compress a weight to packed indices, E4M3 codebooks and E8M0 scales."""
        state_dict = state_dict.copy()
        weight = state_dict.pop("weight")
        codebooks = state_dict.pop("weight_codebook", None)
        scales = state_dict.pop("weight_scale", None)
        importance = state_dict.pop("weight_importance", None)

        codebooks, scales = calculate_codebook(
            weight,
            scheme.weights,
            codebooks=codebooks,
            scales=scales,
            importance=importance,
        )
        packed = codebook_quantize(weight, codebooks, scales, scheme.weights)
        state_dict["weight_packed"] = packed
        state_dict["weight_codebook"] = codebooks
        state_dict["weight_scale"] = scales
        state_dict = cls._remove_symmetric_zp(state_dict, scheme)
        return state_dict

    @classmethod
    def decompress(
        cls,
        state_dict: TensorStateDict,
        scheme: QuantizationScheme,
    ) -> TensorStateDict:
        """Decompress canonical LUT-B tensors to a BF16 logical weight."""
        state_dict = state_dict.copy()
        packed = state_dict.pop("weight_packed")
        codebooks = state_dict["weight_codebook"]
        scales = state_dict.get("weight_scale")
        state_dict["weight"] = codebook_dequantize(
            packed,
            codebooks,
            scales,
            scheme.weights,
            dtype=torch.bfloat16,
        )
        return state_dict

    @classmethod
    def can_compress(
        cls,
        module_type: type,
        scheme: QuantizationScheme,
    ) -> bool:
        return (
            module_type is torch.nn.Linear
            and scheme.weights is not None
            and is_lut_b_quantization(scheme.weights)
        )
