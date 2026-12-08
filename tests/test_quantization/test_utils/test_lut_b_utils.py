# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    calculate_codebook,
    fake_codebook_quantize,
)
from compressed_tensors.quantization.quant_scheme import preset_name_to_scheme
from compressed_tensors.quantization.utils import (
    dequantize_lut_b,
    fake_quantize_lut_b,
    pack_lut_b_indices,
    quantize_lut_b,
    unpack_lut_b_indices,
)
from compressed_tensors.quantization.utils.lut_b import (
    LUT_B_E8M0_BIAS,
    _fit_codebooks,
)
from compressed_tensors.quantization.utils.lut_b_dp import _fit_lut_b_codebooks_dp_eager
from compressed_tensors.utils.impl_backend import ImplBackend


def _lut_b_args(block_n: int, block_k: int, num_bits: int) -> QuantizationArgs:
    """Build user-programmable LUT-B quantization args for a given tile geometry."""
    return QuantizationArgs(
        num_bits=num_bits,
        type="codebook",
        strategy="block",
        block_structure=[block_n, block_k],
    )


# Canonical LUT-B geometry: 8x64 tiles, 3-bit indices (codebook of 8 entries).
CANONICAL_ARGS = _lut_b_args(block_n=8, block_k=64, num_bits=3)


def test_lut_b_index_pack_round_trip():
    indices = torch.randint(0, 8, (5, 512), dtype=torch.uint8)

    packed = pack_lut_b_indices(indices, CANONICAL_ARGS)

    # 512 indices at 3 bits each -> 512 * 3 / 8 = 192 bytes
    assert packed.shape == (5, 192)
    torch.testing.assert_close(unpack_lut_b_indices(packed, CANONICAL_ARGS), indices)


def test_lut_b_index_pack_rejects_out_of_range_indices():
    with pytest.raises(ValueError, match=r"\[0, 7\]"):
        pack_lut_b_indices(torch.tensor([[-1] * 8], dtype=torch.int8), CANONICAL_ARGS)


def test_lut_b_canonical_layout_includes_per_tile_scale():
    codebooks = torch.tensor(
        [[[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0]]],
        dtype=torch.float8_e4m3fn,
    )
    indices = torch.arange(512, dtype=torch.uint8).remainder(8).reshape(1, 1, -1)
    packed = pack_lut_b_indices(indices, CANONICAL_ARGS)
    weight = dequantize_lut_b(packed, codebooks, CANONICAL_ARGS, dtype=torch.float32)

    fitted_codebooks, fitted_scales = calculate_codebook(
        weight,
        CANONICAL_ARGS,
        codebooks=codebooks,
        scales=torch.full((1, 1), LUT_B_E8M0_BIAS, dtype=torch.uint8),
    )
    repacked = quantize_lut_b(weight, CANONICAL_ARGS, fitted_codebooks, fitted_scales)
    reconstructed = dequantize_lut_b(
        repacked,
        fitted_codebooks,
        CANONICAL_ARGS,
        fitted_scales,
        dtype=torch.float32,
    )

    assert repacked.shape == (1, 1, 192)
    assert fitted_codebooks.shape == (1, 1, 8)
    assert fitted_codebooks.dtype == torch.float8_e4m3fn
    assert fitted_scales.shape == (1, 1)
    assert repacked.numel() + fitted_codebooks.numel() + fitted_scales.numel() == 201
    torch.testing.assert_close(reconstructed, weight)


def test_lut_b_calculate_codebook_supports_uncalibrated_weights():
    torch.manual_seed(0)
    weight = torch.randn(8, 64, dtype=torch.float32)

    codebooks, scales = calculate_codebook(weight, CANONICAL_ARGS)
    reconstructed = fake_quantize_lut_b(weight, CANONICAL_ARGS, codebooks, scales)

    assert reconstructed.shape == weight.shape
    assert reconstructed.dtype == weight.dtype
    assert torch.isfinite(reconstructed).all()
    assert (reconstructed - weight).square().mean() < weight.square().mean()


def test_lut_b_weighted_dp_reduces_importance_weighted_error():
    args = _lut_b_args(block_n=1, block_k=12, num_bits=2)
    values = torch.tensor(
        [[0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 10.0, 10.0, 11.0, 11.0, 12.0, 12.0]]
    )
    importance = torch.tensor(
        [[1.0, 1.0, 50.0, 50.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]
    )

    base_indices, base_codebooks = _fit_codebooks(values, args)
    weighted_indices, weighted_codebooks = _fit_codebooks(
        values, args, importance=importance
    )
    base_reconstructed = base_codebooks.float().gather(1, base_indices.long())
    weighted_reconstructed = weighted_codebooks.float().gather(
        1, weighted_indices.long()
    )

    base_error = ((base_reconstructed - values).square() * importance).sum()
    weighted_error = ((weighted_reconstructed - values).square() * importance).sum()
    assert weighted_error < base_error


@pytest.mark.skipif(
    not torch.accelerator.is_available()
    or torch.accelerator.current_accelerator().type != "cuda",
    reason="requires CUDA",
)
@pytest.mark.parametrize("weighted", [False, True])
def test_lut_b_dp_triton_endpoint_matches_eager(weighted):
    torch.manual_seed(17)
    values = torch.randn(4, 64, device="cuda", dtype=torch.float32)
    weights = torch.rand_like(values).add_(0.25).contiguous() if weighted else None

    expected = _fit_lut_b_codebooks_dp_eager(values, 8, weights)
    actual = ImplBackend.call("_fit_lut_b_codebooks_dp_triton", values, 8, weights)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_lut_b_quantize_accepts_per_column_importance():
    torch.manual_seed(7)
    weight = torch.randn(16, 128)
    importance = torch.linspace(0.1, 4.0, 128)

    codebooks, scales = calculate_codebook(
        weight, CANONICAL_ARGS, importance=importance
    )
    packed = quantize_lut_b(weight, CANONICAL_ARGS, codebooks, scales)
    reconstructed = dequantize_lut_b(
        packed, codebooks, CANONICAL_ARGS, scales, dtype=weight.dtype
    )

    assert packed.shape == (2, 2, 192)
    assert codebooks.shape == (2, 2, 8)
    assert scales.shape == (2, 2)
    assert torch.isfinite(reconstructed).all()


def test_lut_b_rejects_invalid_importance():
    weight = torch.randn(8, 64)
    with pytest.raises(ValueError, match="importance must be non-negative"):
        calculate_codebook(weight, CANONICAL_ARGS, importance=-torch.ones(64))
    with pytest.raises(ValueError, match="importance must have shape"):
        calculate_codebook(weight, CANONICAL_ARGS, importance=torch.ones(63))


def test_lut_b_fused_expert_tensors_match_stacked_2d_results():
    torch.manual_seed(1)
    weight = torch.randn(3, 16, 128)

    codebooks, scales = calculate_codebook(weight, CANONICAL_ARGS)
    packed = quantize_lut_b(weight, CANONICAL_ARGS, codebooks, scales)
    reconstructed = dequantize_lut_b(
        packed, codebooks, CANONICAL_ARGS, scales, dtype=weight.dtype
    )
    stacked_qparams = [calculate_codebook(expert, CANONICAL_ARGS) for expert in weight]
    stacked = [
        quantize_lut_b(expert, CANONICAL_ARGS, expert_codebooks, expert_scales)
        for expert, (expert_codebooks, expert_scales) in zip(weight, stacked_qparams)
    ]

    assert packed.shape == (3, 2, 2, 192)
    assert codebooks.shape == (3, 2, 2, 8)
    assert scales.shape == (3, 2, 2)
    assert reconstructed.shape == weight.shape
    torch.testing.assert_close(packed, torch.stack(stacked))
    torch.testing.assert_close(
        codebooks, torch.stack([item[0] for item in stacked_qparams])
    )
    torch.testing.assert_close(
        scales, torch.stack([item[1] for item in stacked_qparams])
    )


def test_lut_b_fake_codebook_quantize_matches_codebook_qdq():
    torch.manual_seed(1)
    weight = torch.randn(8, 64)
    args = preset_name_to_scheme("LUTB", ["Linear"]).weights

    codebooks, scales = calculate_codebook(weight, args)
    reconstructed = fake_codebook_quantize(weight, codebooks, scales, args)

    torch.testing.assert_close(
        reconstructed, fake_quantize_lut_b(weight, args, codebooks, scales)
    )


def test_lut_b_uses_supplied_calibrated_codebook():
    weight = torch.linspace(-1.0, 1.0, 512).reshape(8, 64)
    codebooks = torch.tensor(
        [[[1.0, -1.0, 0.5, -0.5, 0.25, -0.25, 0.0, 2.0]]],
        dtype=torch.float32,
    )

    stored_codebooks, stored_scales = calculate_codebook(
        weight,
        CANONICAL_ARGS,
        codebooks=codebooks,
        scales=torch.full((1, 1), LUT_B_E8M0_BIAS, dtype=torch.uint8),
    )
    packed = quantize_lut_b(weight, CANONICAL_ARGS, stored_codebooks, stored_scales)
    reconstructed = dequantize_lut_b(
        packed,
        stored_codebooks,
        CANONICAL_ARGS,
        stored_scales,
        dtype=torch.float32,
    )

    expected_codebooks = (
        codebooks.to(torch.float8_e4m3fn)
        .to(torch.float32)
        .sort(dim=-1)
        .values.to(torch.float8_e4m3fn)
    )
    torch.testing.assert_close(stored_codebooks, expected_codebooks)
    assert torch.isin(
        reconstructed.flatten(),
        expected_codebooks.to(torch.float32).flatten(),
    ).all()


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
    with pytest.raises(ValueError, match="LUT-B"):
        calculate_codebook(torch.empty(shape), CANONICAL_ARGS)


@pytest.mark.parametrize(
    "block_n,block_k",
    [
        (8, 64),  # canonical block shape
        (16, 96),  # non-canonical block shape
        (8, 128),  # wider block
        (24, 64),  # taller block
    ],
)
def test_lut_b_round_trip_supports_programmable_geometry(block_n, block_k):
    """Block geometry (N, K) is read from args, not hard-coded constants."""
    torch.manual_seed(0)
    num_bits = 3
    args = _lut_b_args(block_n=block_n, block_k=block_k, num_bits=num_bits)
    row_tiles, column_tiles = 2, 3
    weight = torch.randn(
        block_n * row_tiles, block_k * column_tiles, dtype=torch.float32
    )

    codebooks, scales = calculate_codebook(weight, args)
    packed = quantize_lut_b(weight, args, codebooks, scales)

    codebook_size = 1 << num_bits
    packed_tile_bytes = block_n * block_k * num_bits // 8
    assert packed.shape == (row_tiles, column_tiles, packed_tile_bytes)
    assert packed.dtype == torch.uint8
    assert codebooks.shape == (row_tiles, column_tiles, codebook_size)
    assert codebooks.dtype == torch.float8_e4m3fn

    reconstructed = dequantize_lut_b(
        packed, codebooks, args, scales, dtype=torch.float32
    )
    assert reconstructed.shape == weight.shape
    assert torch.isfinite(reconstructed).all()

    # index pack/unpack round-trips for the same geometry
    indices = torch.randint(
        0,
        codebook_size,
        (row_tiles * column_tiles, block_n * block_k),
        dtype=torch.uint8,
    )
    torch.testing.assert_close(
        unpack_lut_b_indices(pack_lut_b_indices(indices, args), args), indices
    )
