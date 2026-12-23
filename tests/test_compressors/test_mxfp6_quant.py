# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from compressed_tensors.compressors.mxfp6 import MXFP6PackedCompressor
from compressed_tensors.compressors.mxfp6.helpers import (
    kE2M3ToFloat,
    pack_fp6_to_uint8,
    unpack_fp6_from_uint8,
)
from compressed_tensors.quantization import preset_name_to_scheme
from compressed_tensors.quantization.lifecycle.forward import fake_quantize
from compressed_tensors.quantization.utils import calculate_qparams
from compressed_tensors.utils.impl_backend import ImplBackend
from tests.testing_utils import requires_gpu


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=requires_gpu(1))])
def device(request):
    return request.param


def test_pack_fp6_layout(device):
    # codes 0b001000, 0b100001, 0b011111, 0b000000 packed little-endian
    values = torch.tensor([[1.0, -0.125, 7.5, 0.0]], device=device)
    assert pack_fp6_to_uint8(values).tolist() == [[0x48, 0xF8, 0x01]]


@requires_gpu(2)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_pack_fp6_on_non_current_device(dtype):
    target = torch.device(torch.accelerator.current_accelerator().type, 1)
    with torch.accelerator.device_index(0):
        values = torch.tensor(
            [[1.0, -0.125, 7.5, 0.0]],
            dtype=dtype,
            device=torch.device(target.type, 0),
        )
        pack_fp6_to_uint8(values)
        packed = pack_fp6_to_uint8(values.to(target))
        assert packed.device == target
        assert packed.tolist() == [[0x48, 0xF8, 0x01]]
        assert torch.accelerator.current_device_index() == 0


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_pack_unpack_fp6_all_codes(device, dtype):
    # Exercise each of the 64 codes in all four positions within a packed word.
    codes = (torch.arange(64)[None, :] + torch.arange(4)[:, None]) % 64
    values = torch.cat([kE2M3ToFloat, -kE2M3ToFloat])[codes].to(device, dtype)
    # Independent byte-layout oracle, starting from known codes, not floats.
    expected = []
    for row in codes.tolist():
        packed_row = []
        for i in range(0, len(row), 4):
            word = sum(code << (6 * j) for j, code in enumerate(row[i : i + 4]))
            packed_row.extend(word.to_bytes(3, byteorder="little"))
        expected.append(packed_row)

    packed = pack_fp6_to_uint8(x=values)
    assert packed.tolist() == expected
    unpacked = unpack_fp6_from_uint8(packed, 4, 64, dtype)
    assert torch.equal(unpacked, values)
    assert torch.equal(torch.signbit(unpacked), torch.signbit(values))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 4), (3, 12), (129, 260)])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "transposed"])
def test_pack_fp6_matches_eager(device, dtype, shape, layout):
    generator = torch.Generator().manual_seed(0)
    table = torch.cat([kE2M3ToFloat, -kE2M3ToFloat])
    values = table[torch.randint(64, shape, generator=generator)].to(device, dtype)
    if layout == "strided":
        # Non-zero storage offset and a non-contiguous inner dimension.
        storage = torch.empty((shape[0], 2 * shape[1] + 1), device=device, dtype=dtype)
        storage[:, 1::2] = values
        values = storage[:, 1::2]
    elif layout == "transposed":
        values = values.T.contiguous().T

    expected = ImplBackend.call("pack_fp6_to_uint8", values)
    packed = pack_fp6_to_uint8(values)
    assert packed.dtype == torch.uint8
    assert packed.device == values.device
    assert packed.is_contiguous()
    assert torch.equal(packed, expected)


@pytest.mark.parametrize("shape", [(0, 4), (4, 0), (0, 0)])
def test_pack_fp6_empty(device, shape):
    packed = pack_fp6_to_uint8(torch.empty(shape, device=device))
    assert packed.shape == (shape[0], 3 * shape[1] // 4)
    assert packed.dtype == torch.uint8


@pytest.mark.parametrize("shape", [(1, 3), (0, 3)])
def test_pack_fp6_invalid_columns(device, shape):
    with pytest.raises(ValueError, match="multiple of 4 columns"):
        pack_fp6_to_uint8(torch.empty(shape, device=device))


def test_mxfp6_compress_decompress(device):
    scheme = preset_name_to_scheme("MXFP6A8", ["Linear"])
    weight = torch.randn(128, 256, dtype=torch.bfloat16, device=device) * 0.05
    groups = weight.reshape(128, 8, 32)
    scale, _ = calculate_qparams(groups.amin(-1), groups.amax(-1), scheme.weights)

    compressed = MXFP6PackedCompressor.compress(
        {"weight": weight, "weight_scale": scale}, scheme
    )
    assert compressed["weight_packed"].shape == (128, 192)
    assert compressed["weight_scale"].dtype == torch.uint8

    decompressed = MXFP6PackedCompressor.decompress(compressed, scheme)
    assert torch.equal(decompressed["weight_scale"], scale)
    expected = fake_quantize(weight, scale, None, scheme.weights)
    assert torch.equal(decompressed["weight"], expected)
