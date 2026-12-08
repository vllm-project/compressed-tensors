# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs, fake_codebook_quantize
from compressed_tensors.quantization.quant_scheme import preset_name_to_scheme
from compressed_tensors.quantization.utils import (
    dequantize_lut_b,
    fake_quantize_lut_b,
    pack_lut_b_indices,
    quantize_lut_b,
    unpack_lut_b_indices,
)


def _lut_b_args(
    block_n: int = 8,
    block_k: int = 64,
    sub_block_structure: list[int] | None = None,
) -> QuantizationArgs:
    return QuantizationArgs(
        num_bits=3,
        type="codebook",
        strategy="block",
        block_structure=[block_n, block_k],
        sub_block_structure=sub_block_structure,
    )


def _format_qparams(weight: torch.Tensor, args: QuantizationArgs):
    block_n, block_k = args.block_structure
    tile_shape = (
        *weight.shape[:-2],
        weight.shape[-2] // block_n,
        weight.shape[-1] // block_k,
    )
    sub_block_n, sub_block_k = args.sub_block_structure or args.block_structure
    scale_count = (block_n // sub_block_n) * (block_k // sub_block_k)
    scale_shape = tile_shape if scale_count == 1 else (*tile_shape, scale_count)
    codebooks = torch.linspace(
        -1.0,
        1.0,
        1 << args.num_bits,
        device=weight.device,
        dtype=torch.float32,
    ).to(torch.float8_e4m3fn)
    codebooks = codebooks.expand(*tile_shape, -1).contiguous()
    scales = torch.full(scale_shape, 127, device=weight.device, dtype=torch.uint8)
    return codebooks, scales


CANONICAL_ARGS = _lut_b_args()


def test_lut_b_index_pack_round_trip():
    indices = torch.randint(0, 8, (5, 512), dtype=torch.uint8)
    packed = pack_lut_b_indices(indices, CANONICAL_ARGS)
    assert packed.shape == (5, 192)
    torch.testing.assert_close(unpack_lut_b_indices(packed, CANONICAL_ARGS), indices)


def test_lut_b_index_pack_rejects_out_of_range_indices():
    with pytest.raises(ValueError, match=r"\[0, 7\]"):
        pack_lut_b_indices(torch.tensor([[-1] * 8], dtype=torch.int8), CANONICAL_ARGS)


def test_lut_b_encode_decode_consumes_precomputed_qparams():
    torch.manual_seed(0)
    weight = torch.randn(16, 128)
    codebooks, scales = _format_qparams(weight, CANONICAL_ARGS)
    packed = quantize_lut_b(weight, CANONICAL_ARGS, codebooks, scales)
    reconstructed = dequantize_lut_b(
        packed, codebooks, CANONICAL_ARGS, scales, dtype=weight.dtype
    )

    assert packed.shape == (2, 2, 192)
    assert codebooks.shape == (2, 2, 8)
    assert scales.shape == (2, 2)
    assert torch.isfinite(reconstructed).all()
    torch.testing.assert_close(
        fake_quantize_lut_b(weight, CANONICAL_ARGS, codebooks, scales), reconstructed
    )


def test_lut_b_sub_block_scale_layout():
    args = _lut_b_args(sub_block_structure=[2, 32])
    weight = torch.randn(16, 128)
    codebooks, scales = _format_qparams(weight, args)
    packed = quantize_lut_b(weight, args, codebooks, scales)
    reconstructed = dequantize_lut_b(packed, codebooks, args, scales)
    assert scales.shape == (2, 2, 8)
    assert reconstructed.shape == weight.shape


def test_lut_b_fused_expert_layout():
    weight = torch.randn(3, 16, 128)
    codebooks, scales = _format_qparams(weight, CANONICAL_ARGS)
    packed = quantize_lut_b(weight, CANONICAL_ARGS, codebooks, scales)
    reconstructed = dequantize_lut_b(packed, codebooks, CANONICAL_ARGS, scales)
    assert packed.shape == (3, 2, 2, 192)
    assert codebooks.shape == (3, 2, 2, 8)
    assert scales.shape == (3, 2, 2)
    assert reconstructed.shape == weight.shape


def test_lut_b_fake_codebook_quantize_matches_low_level_qdq():
    weight = torch.randn(8, 64)
    args = preset_name_to_scheme("LUTB", ["Linear"]).weights
    codebooks, scales = _format_qparams(weight, args)
    high_level = fake_codebook_quantize(weight, codebooks, scales, args)
    low_level = fake_quantize_lut_b(weight, args, codebooks, scales)
    torch.testing.assert_close(high_level, low_level)


def test_lut_b_dequantization_preserves_codebook_order():
    codebooks = torch.tensor(
        [[[4.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0]]],
        dtype=torch.float8_e4m3fn,
    )
    indices = torch.zeros((1, 1, 512), dtype=torch.uint8)
    packed = pack_lut_b_indices(indices, CANONICAL_ARGS)
    reconstructed = dequantize_lut_b(
        packed, codebooks, CANONICAL_ARGS, dtype=torch.float32
    )
    torch.testing.assert_close(reconstructed, torch.full((8, 64), 4.0))


@pytest.mark.parametrize("shape", [(7, 64), (8, 63), (8, 64, 1)])
def test_lut_b_rejects_noncanonical_weight_shapes(shape):
    args = CANONICAL_ARGS
    with pytest.raises(ValueError, match="LUT-B"):
        quantize_lut_b(
            torch.empty(shape),
            args,
            torch.empty((1, 1, 8), dtype=torch.float8_e4m3fn),
            torch.full((1, 1), 127, dtype=torch.uint8),
        )
