# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from compressed_tensors.compressors.base import BaseCompressor
from compressed_tensors.config import CompressionFormat
from compressed_tensors.quantization import (
    QuantizationScheme,
    codebook_dequantize,
    codebook_quantize,
)
from compressed_tensors.quantization.utils import is_lut_b_quantization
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
        if codebooks is None or scales is None:
            raise ValueError(
                "LUT-B compression requires fitted weight_codebook and weight_scale; "
                "fit them in the quantization observer before compression"
            )
        if scales.device.type != "meta" and torch.any(scales == 0xFF):
            raise ValueError(
                "LUT-B weight_scale is uninitialized; fit it in the quantization "
                "observer before compression"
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
