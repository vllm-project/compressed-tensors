# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Packing of FP6 E2M3 values: each value maps to its 6-bit code (sign in bit 5),
and four consecutive codes are packed little-endian into three bytes.
"""

import torch
from compressed_tensors.utils.impl_backend import ImplBackend
from compressed_tensors.utils.triton import tl, triton, triton_req


__all__ = ["pack_fp6_to_uint8", "unpack_fp6_from_uint8"]


# magnitudes of the 32 non-negative E2M3 codes, in code order
kE2M3ToFloat = torch.tensor(
    [m / 8 for m in range(8)]
    + [(1 + m / 8) * 2**e for e in range(3) for m in range(8)]
)


@triton.jit
def _pack_fp6_kernel(x_ptr, packed_ptr, numel, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets, offsets < numel, other=0.0).to(tl.float32)
    magnitude = tl.abs(x)

    # Valid E2M3 values are exact in float32. For normal values, keep the
    # exponent and three mantissa bits and change the bias from 127 to 1.
    # Subnormals are multiples of 1/8. Read the sign bit to preserve -0.0.
    codes = tl.where(
        magnitude < 1.0,
        (magnitude * 8).to(tl.int32),
        (magnitude.to(tl.int32, bitcast=True) >> 20) - (126 << 3),
    )
    codes |= (x.to(tl.int32, bitcast=True) >> 26) & 0x20

    shifts = tl.arange(0, 4)
    codes = codes.reshape((BLOCK_SIZE // 4, 4))
    # The four codes occupy disjoint bits, so summation is equivalent to OR.
    word = tl.sum(codes << (6 * shifts[None, :]), axis=1)
    groups = tl.program_id(0).to(tl.int64) * (BLOCK_SIZE // 4) + tl.arange(
        0, BLOCK_SIZE // 4
    )
    byte_offsets = groups[:, None] * 3 + shifts[None, :]
    tl.store(
        packed_ptr + byte_offsets,
        (word[:, None] >> (8 * shifts[None, :])) & 0xFF,
        (groups[:, None] < numel // 4) & (shifts[None, :] < 3),
    )


@ImplBackend.register("pack_fp6_to_uint8", lambda x: triton_req(x), 0)
def pack_fp6_to_uint8_triton(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    if n % 4 != 0:
        raise ValueError("tensor must have a multiple of 4 columns for fp6 packing")

    packed = torch.empty((m, 3 * n // 4), dtype=torch.uint8, device=x.device)
    if x.numel():
        block_size = 1024
        # Triton launches on the current accelerator, which may differ from x.
        with torch.accelerator.device_index(x.device.index):
            _pack_fp6_kernel[(triton.cdiv(x.numel(), block_size),)](
                x.contiguous(), packed, x.numel(), block_size
            )
    return packed


@ImplBackend.entrypoint("pack_fp6_to_uint8")
def pack_fp6_to_uint8(x: torch.Tensor) -> torch.Tensor:
    """
    Packs a [m, n] tensor of E2M3 values into a [m, 3 * n // 4] uint8 tensor.
    Assumes x contains only valid E2M3 values, e.g. the output of cast_to_fp6.
    """
    m, n = x.shape
    if n % 4 != 0:
        raise ValueError("tensor must have a multiple of 4 columns for fp6 packing")

    table = kE2M3ToFloat.to(x.device)
    codes = torch.searchsorted(table, x.abs().float()).to(torch.int32)
    codes |= torch.signbit(x).to(torch.int32) << 5

    codes = codes.reshape(m, n // 4, 4)
    word = (
        codes[..., 0] | codes[..., 1] << 6 | codes[..., 2] << 12 | codes[..., 3] << 18
    )
    packed = torch.stack([word, word >> 8, word >> 16], dim=-1) & 0xFF
    return packed.to(torch.uint8).reshape(m, 3 * n // 4)


def unpack_fp6_from_uint8(
    a: torch.Tensor, m: int, n: int, dtype: torch.dtype | None = torch.bfloat16
) -> torch.Tensor:
    """
    Unpacks a [m, 3 * n // 4] uint8 tensor into a [m, n] tensor of E2M3 values.
    """
    b = a.reshape(m, n // 4, 3).to(torch.int32)
    word = b[..., 0] | b[..., 1] << 8 | b[..., 2] << 16
    codes = torch.stack([word >> shift & 0x3F for shift in (0, 6, 12, 18)], dim=-1)

    values = kE2M3ToFloat.to(a.device)[codes & 0x1F]
    values = torch.where(codes & 0x20 != 0, -values, values)
    return values.reshape(m, n).to(dtype)
