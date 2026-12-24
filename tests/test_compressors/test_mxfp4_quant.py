# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from compressed_tensors.compressors.mx_utils import (
    compress_mx_scale,
    decompress_mx_scale,
)
from compressed_tensors.compressors.mxfp4.base import MXFP4PackedCompressor
from compressed_tensors.compressors.mxfp6.base import MXFP6PackedCompressor
from compressed_tensors.compressors.mxfp8.base import MXFP8QuantizationCompressor
from compressed_tensors.compressors.nvfp4.helpers import pack_fp4_to_uint8
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    QuantizationStrategy,
    QuantizationType,
)
from compressed_tensors.quantization.utils import calculate_qparams


def test_compress_scale_without_scale_dtype():
    """
    Test that MXFP4 compressor handles missing scale_dtype.

    (backward compatibility)
    """
    # Create a scale tensor
    scale = torch.randn(10, dtype=torch.bfloat16).abs() + 1e-6  # Ensure positive values

    # Create QuantizationArgs without scale_dtype (as in older models)
    quant_args = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.FLOAT,
        symmetric=True,
        group_size=32,
        # scale_dtype is not set (defaults to None)
    )

    # This should not raise an error and should default to uint8
    compressed_scale = MXFP4PackedCompressor._compress_scale(scale, quant_args)

    # Verify the output dtype is uint8
    assert compressed_scale.dtype == torch.uint8


def test_compress_scale_with_scale_dtype():
    """Test that MXFP4 compressor respects explicit scale_dtype"""
    # Create a scale tensor
    scale = torch.randn(10, dtype=torch.bfloat16).abs() + 1e-6  # Ensure positive values

    # Create QuantizationArgs with explicit scale_dtype
    quant_args = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.FLOAT,
        symmetric=True,
        group_size=32,
        scale_dtype=torch.uint8,
    )

    # Compress the scale
    compressed_scale = MXFP4PackedCompressor._compress_scale(scale, quant_args)

    # Verify the output dtype matches the specified scale_dtype
    assert compressed_scale.dtype == torch.uint8


def test_decompress_decodes_mx_scales_and_restores_weight():
    quant_args = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.FLOAT,
        symmetric=True,
        group_size=32,
        scale_dtype=torch.uint8,
    )
    # group_size=32 is the source of truth, so each scale group covers 32
    # weight columns. Use two groups (scales 0.25 and 0.5) spanning 64 columns.
    scale = torch.tensor([[0.25, 0.5]], dtype=torch.bfloat16)
    group_values = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.bfloat16)
    fp4_values = group_values.repeat(16).unsqueeze(0)  # (1, 64)
    packed = pack_fp4_to_uint8(fp4_values)

    decompressed = MXFP4PackedCompressor.decompress(
        {
            "weight_packed": packed,
            "weight_scale": MXFP4PackedCompressor._compress_scale(scale, quant_args),
        },
        QuantizationScheme(targets=["Linear"], weights=quant_args),
    )

    expected_group0 = group_values * 0.25  # first 32 columns
    expected_group1 = group_values * 0.5  # last 32 columns
    expected_weight = torch.cat(
        [expected_group0.repeat(8), expected_group1.repeat(8)]
    ).unsqueeze(0)

    assert torch.equal(decompressed["weight_scale"], scale)
    assert torch.equal(decompressed["weight"], expected_weight)


def test_compress_and_decompress_mx_scale_bounds():
    """compress_mx_scale must clamp out-of-range/zero/inf scales to finite E8M0
    [0, 254], map NaN/negative scales to 255, and decompress_mx_scale must
    decode all 256 E8M0 bytes consistently with OCP MX v1.0."""
    scales_f32 = torch.tensor(
        [
            0.0,
            2.0**-128,
            2.0**-127,
            1.0,
            2.0**127,
            float("inf"),
            float("nan"),
            -1.0,
        ],
        dtype=torch.float32,
    )
    assert compress_mx_scale(scales_f32, torch.uint8).tolist() == [
        0,
        0,
        0,
        127,
        254,
        254,
        255,
        255,
    ]

    # Float64 values strictly above 2^127 must clamp to 254, not wrap around.
    scales_f64 = torch.tensor(
        [2.0**128, 2.0**129, 2.0**-200], dtype=torch.float64
    )
    assert compress_mx_scale(scales_f64, torch.uint8).tolist() == [254, 254, 0]

    # All 256 E8M0 uint8 codes: 0..254 are 2^(e-127), 255 is NaN.
    all_codes = torch.arange(256, dtype=torch.uint8)
    decoded = decompress_mx_scale(all_codes)
    assert decoded.dtype == torch.bfloat16
    assert torch.isfinite(decoded[:255]).all()
    assert torch.isnan(decoded[255])
    if hasattr(torch, "float8_e8m0fnu"):
        ref = all_codes.view(torch.float8_e8m0fnu).to(torch.bfloat16)
        assert torch.equal(decoded[:255], ref[:255])
        assert torch.isnan(ref[255])

    # Meta device compatibility.
    meta_scale = torch.empty((4, 2), dtype=torch.bfloat16, device="meta")
    meta_c = compress_mx_scale(meta_scale, torch.uint8)
    assert meta_c.device.type == "meta" and meta_c.dtype == torch.uint8
    meta_d = decompress_mx_scale(meta_c)
    assert meta_d.device.type == "meta" and meta_d.dtype == torch.bfloat16


@pytest.mark.parametrize(
    "num_bits,compressor_cls",
    [
        (4, MXFP4PackedCompressor),
        (6, MXFP6PackedCompressor),
        (8, MXFP8QuantizationCompressor),
    ],
)
def test_mxfp_float16_small_zero_and_large_groups_roundtrip(num_bits, compressor_cls):
    """End-to-end MXFP4/MXFP6/MXFP8 compression on float16 weights must preserve
    subnormal and large weight groups instead of wiping them to zero."""
    args = QuantizationArgs(
        num_bits=num_bits,
        type=QuantizationType.FLOAT,
        strategy=QuantizationStrategy.GROUP,
        group_size=32,
        symmetric=True,
        scale_dtype=torch.uint8,
    )
    scheme = QuantizationScheme(targets=["Linear"], weights=args)
    weight = torch.stack(
        [
            torch.full((32,), 3e-5, dtype=torch.float16),
            torch.zeros((32,), dtype=torch.float16),
            torch.full((32,), 60000.0, dtype=torch.float16),
            torch.full((32,), 1.0, dtype=torch.float16),
        ]
    )
    scale, _ = calculate_qparams(weight.amin(dim=-1), weight.amax(dim=-1), args)
    compressed = compressor_cls.compress(
        {"weight": weight, "weight_scale": scale}, scheme
    )
    decompressed = compressor_cls.decompress(compressed, scheme)

    # Subnormal group (~3e-5) and large group (60000) must stay accurate, not 0.
    assert torch.allclose(
        decompressed["weight"][0].float(), weight[0].float(), rtol=0.15, atol=0.0
    )
    assert torch.equal(
        decompressed["weight"][1].float(), torch.zeros(32, dtype=torch.float32)
    )
    assert torch.allclose(
        decompressed["weight"][2].float(), weight[2].float(), rtol=0.15, atol=0.0
    )
    assert torch.allclose(
        decompressed["weight"][3].float(), weight[3].float(), rtol=0.05, atol=0.0
    )
    # Zero group stores smallest float16 E8M0 exponent (103), not 127 (scale=1).
    assert compressed["weight_scale"][1].item() == 103
