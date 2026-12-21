# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from compressed_tensors.compressors.mxfp4.base import MXFP4PackedCompressor
from compressed_tensors.compressors.nvfp4.base import NVFP4PackedCompressor
from compressed_tensors.compressors.nvfp4.helpers import (
    pack_fp4_to_uint8,
    quantize_and_pack_fp4,
    unpack_fp4_from_uint8,
)
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    QuantizationType,
    preset_name_to_scheme,
)
from compressed_tensors.quantization.lifecycle.forward import quantize
from compressed_tensors.utils.impl_backend import ImplBackend


_FP4_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def test_pack_unpack():
    x = torch.Tensor(
        [
            [-0.5000, -6.0000, -0.5000, -1.5000, -1.0000, 6.0000, 0.0000, -0.0000],
            [-1.0000, -6.0000, -0.5000, -0.0000, 0.5000, 0.5000, -0.0000, 0.0000],
            [-3.0000, -6.0000, -0.5000, -2.0000, -0.5000, -1.5000, -0.0000, -0.0000],
            [1.5000, 6.0000, -0.0000, -0.5000, 1.0000, 1.0000, -0.0000, 0.0000],
        ]
    )

    dense_dtype = torch.bfloat16
    x = x.to(dense_dtype)
    m, n = x.shape
    packed = pack_fp4_to_uint8(x)
    assert packed.dtype == torch.uint8
    unpacked = unpack_fp4_from_uint8(packed, m, n, dtype=dense_dtype)
    assert unpacked.dtype == dense_dtype

    assert torch.equal(unpacked, x)  # misleading as -0 and 0 are considered equal
    sign_bitx = torch.signbit(x)
    sign_bitout = torch.signbit(unpacked)
    assert torch.equal(sign_bitout, sign_bitx)


@pytest.fixture(params=["cpu", "cuda"])
def fp4_device(request):
    if request.param == "cuda":
        accelerator = torch.accelerator.current_accelerator(check_available=True)
        if accelerator is None or accelerator.type != "cuda":
            pytest.skip("CUDA not available")
    return request.param


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, None])
def test_unpack_fp4_all_bytes(fp4_device, dtype):
    # Transposing exercises non-contiguous inputs. Each row fixes the low nibble.
    packed = torch.arange(256, dtype=torch.uint8).to(fp4_device).reshape(16, 16).T
    values = torch.cat((_FP4_VALUES, -_FP4_VALUES)).to(dtype=dtype)
    expected = torch.cartesian_prod(values, values).reshape(16, 32)
    result = unpack_fp4_from_uint8(packed, 16, 32, dtype=dtype)
    assert result.device == packed.device
    assert result.dtype == expected.dtype
    # Compare bytes so swapping positive and negative zero fails the test.
    assert torch.equal(result.cpu().view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize(
    "preset,compressor",
    [("MXFP4A16", MXFP4PackedCompressor), ("NVFP4A16", NVFP4PackedCompressor)],
)
def test_decompress_fp4_pairs(fp4_device, preset, compressor):
    scheme = preset_name_to_scheme(preset, ["Linear"])
    group = scheme.weights.group_size
    packed = torch.arange(256, dtype=torch.uint8).reshape(8, 32)
    # Alternating scales exercise both sides of each group boundary.
    scale = torch.tensor([0.25, 0.5]).repeat(8, 32 // group)
    state = {"weight_packed": packed.to(fp4_device)}
    if preset == "MXFP4A16":
        state["weight_scale"] = (scale.log2() + 127).byte().to(fp4_device)
    else:
        state["weight_scale"] = scale.to(torch.float8_e4m3fn).to(fp4_device)
        state["weight_global_scale"] = torch.tensor([2.0], device=fp4_device)
        scale = scale / 2

    values = torch.cat((_FP4_VALUES, -_FP4_VALUES))
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).long().reshape(8, 64)
    expected = (values[codes] * scale.repeat_interleave(group, dim=1)).bfloat16()
    result = compressor.decompress(state, scheme)["weight"]
    assert result.device == state["weight_packed"].device
    assert result.dtype == expected.dtype
    assert torch.equal(result.cpu().view(torch.uint8), expected.view(torch.uint8))


def test_unpack_fp4_none_preserves_type_promotion():
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        packed = torch.tensor([[0x80]], dtype=torch.uint8)
        result = unpack_fp4_from_uint8(packed, 1, 2, dtype=None)
        assert result.dtype == torch.float64
    finally:
        torch.set_default_dtype(original)


def test_pack_unpack_odd_dims():
    x = torch.Tensor(
        [
            [-0.5000, -6.0000, -0.5000, -1.5000, -1.0000, 6.0000, 0.0000],
            [-1.0000, -6.0000, -0.5000, -0.0000, 0.5000, 0.5000, -0.0000],
            [1.5000, 6.0000, -0.0000, -0.5000, 1.0000, 1.0000, -0.0000],
        ]
    )

    with pytest.raises((ValueError, torch._dynamo.exc.Unsupported)):
        _ = pack_fp4_to_uint8(x)


def test_compress_scale_without_scale_dtype():
    """
    Test that NVFP4 compressor handles missing scale_dtype.

    (backward compatibility)
    """
    # Create a scale tensor
    scale = torch.randn(10, dtype=torch.bfloat16)

    # Create QuantizationArgs without scale_dtype (as in older models)
    quant_args = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.FLOAT,
        symmetric=True,
        group_size=16,
        # scale_dtype is not set (defaults to None)
    )

    # This should not raise an error and should default to float8_e4m3fn
    compressed_scale = NVFP4PackedCompressor._compress_scale(scale, quant_args)

    # Verify the output dtype is float8_e4m3fn
    assert compressed_scale.dtype == torch.float8_e4m3fn


@pytest.mark.skipif(
    not torch.accelerator.is_available(), reason="CUDA required for Triton backend"
)
@pytest.mark.parametrize(
    "x",
    [
        # minimal 1×2 case
        torch.tensor([[0.0, 0.5]]),
        # all positive FP4 values packed in pairs
        _FP4_VALUES.unsqueeze(0).expand(2, -1).clone(),
        # negatives
        (-_FP4_VALUES).unsqueeze(0).expand(2, -1).clone(),
        # larger 2-D tensor (rows × even cols)
        _FP4_VALUES.repeat(32).reshape(16, 16),
    ],
)
def test_pack_fp4_to_uint8_backends_match(x):
    torch_out = pack_fp4_to_uint8(x.cpu())  # CPU → torch fallback
    triton_out = ImplBackend.call(
        "pack_fp4_to_uint8_triton", x.to(torch.bfloat16).cuda()
    ).cpu()

    assert torch_out.shape == triton_out.shape
    assert torch.equal(
        torch_out, triton_out
    ), f"Packed bytes differ:\ntorch:  {torch_out}\ntriton: {triton_out}"


@pytest.mark.parametrize(
    "m,n",
    [
        (4, 16),
        (32, 64),
        (64, 128),
        (256, 512),
        (1024, 1024),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("symmetric", [True, False])
def test_quantize_and_pack_fused(m, n, dtype, symmetric):
    """Test that fused quantize+pack produces identical results to separate ops."""
    if not torch.accelerator.is_available():
        pytest.skip("CUDA not available")

    device = "cuda"
    group_size = 16

    x = torch.randn(m, n, dtype=dtype, device=device)
    scale = torch.rand(m, n // group_size, dtype=dtype, device=device) + 0.1
    global_scale = torch.tensor(1.0, device=device)

    if symmetric:
        zero_point = None
    else:
        zero_point = torch.randn(m, n // group_size, dtype=dtype, device=device) * 0.5

    args = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.FLOAT,
        group_size=group_size,
        symmetric=symmetric,
    )

    # Separate approach: quantize then pack
    quantized = quantize(
        x=x.clone(),
        scale=scale,
        global_scale=global_scale,
        zero_point=zero_point,
        args=args,
    )
    packed_separate = pack_fp4_to_uint8(quantized)

    # Fused approach: single kernel
    packed_fused = quantize_and_pack_fp4(
        x.clone(),
        scale,
        global_scale=global_scale,
        zero_point=zero_point,
        group_size=group_size,
    )

    assert torch.equal(packed_separate, packed_fused)


def test_quantize_and_pack_fused_boundary_values():
    """Test fused kernel handles FP4 boundary values correctly."""
    if not torch.accelerator.is_available():
        pytest.skip("CUDA not available")

    device = "cuda"
    group_size = 16

    # Test exact boundary values for FP4 rounding thresholds
    # Use multiple rows and groups to avoid edge case with single group
    boundary_values = torch.tensor(
        [
            0.25,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5.0,
            6.0,
            -0.25,
            -0.75,
            -1.25,
            -1.75,
            -2.5,
            -3.5,
            -5.0,
            -6.0,
        ],
        dtype=torch.bfloat16,
        device=device,
    )
    # Create a 4x32 tensor by repeating boundary values
    x = boundary_values.repeat(8).reshape(4, 32)
    scale = torch.ones(4, 2, dtype=torch.bfloat16, device=device)
    global_scale = torch.tensor(1.0, device=device)

    args = QuantizationArgs(
        num_bits=4, type=QuantizationType.FLOAT, group_size=group_size, symmetric=True
    )

    quantized = quantize(
        x=x.clone(), scale=scale, global_scale=global_scale, zero_point=None, args=args
    )
    packed_separate = pack_fp4_to_uint8(quantized)

    packed_fused = quantize_and_pack_fp4(
        x.clone(),
        scale,
        global_scale=global_scale,
        group_size=group_size,
    )

    assert torch.equal(packed_separate, packed_fused)


def test_nvfp4_compress_meta_device():
    scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=4, type=QuantizationType.FLOAT, group_size=16
        ),
    )
    m, n = 128, 64
    state_dict = {
        "weight": torch.empty(m, n, device="meta"),
        "weight_scale": torch.empty(m, n // 16, device="meta"),
    }

    compressed = NVFP4PackedCompressor.compress(state_dict, scheme)

    assert "weight" not in compressed
    assert "weight_packed" in compressed
    assert "weight_scale" in compressed
    assert compressed["weight_packed"].device.type == "meta"
    assert compressed["weight_packed"].shape == (m, n // 2)
    assert compressed["weight_packed"].dtype == torch.uint8
    assert compressed["weight_scale"].device.type == "meta"
    assert compressed["weight_scale"].shape == (m, n // 16)
    assert compressed["weight_scale"].dtype == torch.float8_e4m3fn
