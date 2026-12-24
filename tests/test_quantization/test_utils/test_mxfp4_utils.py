# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
    round_to_quantized_type_dtype,
)
from compressed_tensors.quantization.utils import (
    calculate_qparams,
    generate_mx_scales,
    maybe_convert_from_mx_exp,
    round_to_power_2,
)


def test_round_power_2_noise():
    powers = torch.Tensor(
        [
            [2**-10, 2**-9, 2**-8, 2**-7, 2**-6],
            [2**-5, 2**-4, 2**-3, 2**-2, 2**-1],
            [2**0, 2**1, 2**-10, 2**-9, 2**-8],
            [2**-7, 2**-6, 2**-5, 2**-4, 2**-3],
            [2**-2, 2**-1, 2**0, 2**1, 2**-10],
        ]
    ).to(torch.bfloat16)

    noise = torch.rand_like(powers) * 0.2
    powers_noisy = powers * (1 + noise)
    rounded = round_to_power_2(powers_noisy)
    assert torch.equal(rounded, powers)


def test_round_power_2():
    x = torch.Tensor(
        (
            [5.687891, -8.291567, -1.540329, -0.315635, 0.965272],
            [-6.944130, 0.073246, -0.451778, 8.571118, -9.856593],
            [-0.040571, -0.708509, 2.485657, -4.003352, -0.995600],
            [0.224199, 5.032586, -1.309816, -0.621958, 7.290238],
            [-9.848001, -0.290731, 1.501562, 0.379829, -5.312081],
        )
    ).to(torch.bfloat16)
    x_rounded = torch.Tensor(
        (
            [4.000000, -8.000000, -1.000000, -0.250000, 1.000000],
            [-4.000000, 0.062500, -0.500000, 8.000000, -8.000000],
            [-0.0312, -0.500000, 2.000000, -4.000000, -1.000000],
            [0.250000, 4.000000, -1.000000, -0.500000, 8.000000],
            [-8.000000, -0.250000, 1.000000, 0.250000, -4.000000],
        )
    ).to(torch.bfloat16)
    rounded = round_to_power_2(x)
    assert torch.equal(rounded, x_rounded)


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64]
)
def test_mxfp4_scales_e2e(dtype):
    from compressed_tensors.quantization.quant_args import (
        QuantizationArgs,
        QuantizationStrategy,
        QuantizationType,
    )

    mock_weight = torch.normal(mean=0.0002, std=0.0576, size=(2880, 2880))

    x = mock_weight.reshape(*mock_weight.shape[:-1], -1, 32).to(dtype)
    min_vals = torch.amin(x, dim=-1)
    max_vals = torch.amax(x, dim=-1)

    min_vals = torch.min(min_vals, torch.zeros_like(min_vals))
    max_vals = torch.max(max_vals, torch.zeros_like(max_vals))
    block_max = torch.max(torch.abs(min_vals), torch.abs(max_vals))

    args = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.FLOAT,
        strategy=QuantizationStrategy.GROUP,
        group_size=32,
        scale_dtype=torch.uint8,
        zp_dtype=torch.uint8,
    )

    scales = generate_mx_scales(block_max, num_bits=4)
    scales = round_to_quantized_type_dtype(scales, dtype=args.scale_dtype)

    converted_ct = maybe_convert_from_mx_exp(args=args, scale=scales)

    scales_exp = torch.log2(converted_ct)
    block_max_exp = torch.floor(torch.log2(round_to_power_2(block_max))) - 2
    assert torch.equal(scales_exp, block_max_exp)


@pytest.mark.parametrize("elem_mantissa", [1, 3])
def test_round_to_power_2_float16_exhaustive(elem_mantissa):
    """All finite float16 inputs (including subnormals and negatives) must match
    the float32 reference after casting back to float16."""
    all_u16 = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16)
    all_fp16 = all_u16.view(torch.float16)
    finite = all_fp16[torch.isfinite(all_fp16)]

    got = round_to_power_2(finite, elem_mantissa)
    expected = round_to_power_2(finite.to(torch.float32), elem_mantissa).to(
        torch.float16
    )

    assert torch.equal(got, expected)
    assert torch.equal(torch.signbit(got), torch.signbit(expected))
    # Positive subnormals must never be wiped to zero.
    pos_subnormals = finite[(finite > 0) & (finite < torch.finfo(torch.float16).tiny)]
    assert (round_to_power_2(pos_subnormals, elem_mantissa) > 0).all()


@pytest.mark.parametrize("num_bits", [4, 6, 8])
def test_generate_mx_scales_float16_all_finite_positive(num_bits):
    """Every positive finite float16 value (from smallest subnormal to 65504)
    must produce the exact same E8M0 exponent as float32 without overflowing."""
    all_u16 = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16)
    all_fp16 = all_u16.view(torch.float16)
    pos_finite = all_fp16[torch.isfinite(all_fp16) & (all_fp16 > 0)]

    got = generate_mx_scales(pos_finite, num_bits=num_bits)
    expected = generate_mx_scales(pos_finite.to(torch.float32), num_bits=num_bits).to(
        torch.float16
    )

    assert got.dtype == torch.float16
    assert torch.isfinite(got).all()
    assert torch.equal(got, expected)


@pytest.mark.parametrize("num_bits", [4, 6, 8])
def test_calculate_qparams_mx_float16_extremes_and_meta(num_bits):
    """MX calculate_qparams on float16 must preserve subnormal and large values
    and clamp underflowed/zero scales to the smallest float16 power of 2."""
    args = QuantizationArgs(
        num_bits=num_bits,
        type=QuantizationType.FLOAT,
        strategy=QuantizationStrategy.GROUP,
        group_size=32,
        symmetric=True,
        scale_dtype=torch.uint8,
    )
    mags = torch.tensor(
        [0.0, 1e-7, 3e-5, 1.0, 60000.0, 65504.0],
        dtype=torch.float16,
    )
    scales, _ = calculate_qparams(-mags, mags, args)

    finfo = torch.finfo(torch.float16)
    min_fp16_pow2 = finfo.tiny * finfo.eps  # 2^-24

    assert scales.dtype == torch.float16
    assert torch.isfinite(scales).all()
    assert (scales > 0).all()
    # Zero group clamps to 2^-24, not 1.0.
    assert scales[0].item() == pytest.approx(min_fp16_pow2, rel=0, abs=0)
    # 3e-5 (~2^-15) must get a small subnormal-derived scale, not 1.0.
    expected_small = 2.0 ** (-15 - (8 if num_bits == 8 else 2))
    assert scales[2].item() == pytest.approx(expected_small, rel=0, abs=0)
    # 60000 / 65504 must remain finite (not inf).
    assert torch.isfinite(scales[4]) and torch.isfinite(scales[5])

    # Meta device must work without touching tensor values.
    meta_t = torch.empty((4, 2), dtype=torch.float16, device="meta")
    meta_s, meta_zp = calculate_qparams(meta_t, meta_t, args)
    assert meta_s.device.type == "meta"
    assert meta_zp.device.type == "meta"
