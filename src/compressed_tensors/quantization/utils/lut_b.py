# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Canonical logical LUT-B storage and QDQ utilities.

Tiles remain in logical weight order. Runtime backends may swizzle these tensors
into their kernel-specific layouts after checkpoint loading.

The tile geometry (block shape, codebook size and packed byte count) is derived
from ``block_structure`` and ``num_bits``. The scale tensor geometry is derived
from ``sub_block_structure``; omitting it keeps one scale per codebook tile.
Callers are expected to have validated the args with
:func:`is_lut_b_quantization` first. A codebook tile stores one or more uint8
E8M0 exponents alongside its normalized E4M3 codebook.
"""

import torch
from compressed_tensors.quantization.quant_args import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)


__all__ = [
    "dequantize_lut_b",
    "fake_quantize_lut_b",
    "is_lut_b_quantization",
    "pack_lut_b_indices",
    "quantize_lut_b",
    "unpack_lut_b_indices",
]


LUT_B_MAX_TILES_PER_CHUNK = 4096
LUT_B_E8M0_BIAS = 127


def is_lut_b_quantization(args: QuantizationArgs) -> bool:
    """Return whether quantization args describe the canonical LUT-B format."""
    if args.block_structure is None:
        return False
    sub_block = args.sub_block_structure or args.block_structure
    return (
        args.type == QuantizationType.CODEBOOK
        and args.num_bits == 3
        and args.strategy == QuantizationStrategy.BLOCK
        and isinstance(args.block_structure, list)
        and len(args.block_structure) == 2
        and args.scale_dtype in (None, torch.uint8)
        and isinstance(sub_block, list)
        and len(sub_block) == 2
        and all(
            block_size % sub_block_size == 0
            for block_size, sub_block_size in zip(args.block_structure, sub_block)
        )
    )


def pack_lut_b_indices(indices: torch.Tensor, args: QuantizationArgs) -> torch.Tensor:
    """Pack eight 3-bit LUT indices into three bytes."""
    if args.num_bits != 3:
        raise ValueError(
            f"LUT-B packing currently supports only num_bits=3, got {args.num_bits}"
        )
    if indices.shape[-1] % 8 != 0:
        raise ValueError("The number of LUT indices must be divisible by 8")
    if indices.device.type != "meta" and torch.any((indices < 0) | (indices > 7)):
        raise ValueError("LUT-B indices must be in the range [0, 7]")

    index_groups = indices.reshape(*indices.shape[:-1], -1, 8).to(torch.int32)
    words = torch.zeros(
        index_groups.shape[:-1],
        dtype=torch.int32,
        device=indices.device,
    )
    for index in range(8):
        words |= index_groups[..., index] << (3 * index)

    return (
        torch.stack(
            (
                words & 0xFF,
                (words >> 8) & 0xFF,
                (words >> 16) & 0xFF,
            ),
            dim=-1,
        )
        .to(torch.uint8)
        .flatten(start_dim=-2)
    )


def unpack_lut_b_indices(packed: torch.Tensor, args: QuantizationArgs) -> torch.Tensor:
    """Unpack three-byte groups into eight 3-bit LUT indices."""
    if args.num_bits != 3:
        raise ValueError(
            f"LUT-B packing currently supports only num_bits=3, got {args.num_bits}"
        )
    if packed.shape[-1] % 3 != 0:
        raise ValueError("The number of packed bytes must be divisible by 3")

    byte_groups = packed.reshape(*packed.shape[:-1], -1, 3).to(torch.int32)
    words = (
        byte_groups[..., 0] | (byte_groups[..., 1] << 8) | (byte_groups[..., 2] << 16)
    )
    return (
        torch.stack(
            tuple((words >> (3 * index)) & 0x7 for index in range(8)),
            dim=-1,
        )
        .to(torch.uint8)
        .flatten(start_dim=-2)
    )


def _validate_weight(
    weight: torch.Tensor, args: QuantizationArgs
) -> tuple[torch.Size, int, int]:
    if weight.ndim < 2:
        raise ValueError(
            f"LUT-B expects a weight with at least two dimensions, got {weight.shape}"
        )

    block_n, block_k = args.block_structure
    leading_shape = weight.shape[:-2]
    rows, columns = weight.shape[-2:]
    if rows % block_n != 0 or columns % block_k != 0:
        raise ValueError(
            "LUT-B requires the final weight dimensions to be divisible by "
            f"({block_n}, {block_k}), got ({rows}, {columns})"
        )
    return leading_shape, rows, columns


def _weight_to_tiles(weight: torch.Tensor, args: QuantizationArgs) -> torch.Tensor:
    block_n, block_k = args.block_structure
    leading_shape, rows, columns = _validate_weight(weight, args)
    leading_dims = len(leading_shape)
    return (
        weight.reshape(
            *leading_shape,
            rows // block_n,
            block_n,
            columns // block_k,
            block_k,
        )
        .permute(
            *range(leading_dims),
            leading_dims,
            leading_dims + 2,
            leading_dims + 1,
            leading_dims + 3,
        )
        .reshape(-1, block_n * block_k)
    )


def _lut_b_scale_geometry(
    args: QuantizationArgs,
) -> tuple[int, int, int, int, int, int]:
    """Return tile and scale-block geometry plus scale count per tile."""
    block_n, block_k = args.block_structure
    sub_block_n, sub_block_k = args.sub_block_structure or args.block_structure
    if block_n % sub_block_n or block_k % sub_block_k:
        raise ValueError(
            "LUT-B sub_block_structure must divide block_structure; got "
            f"{args.sub_block_structure} inside {args.block_structure}"
        )
    scale_rows = block_n // sub_block_n
    scale_columns = block_k // sub_block_k
    return (
        block_n,
        block_k,
        sub_block_n,
        sub_block_k,
        scale_rows * scale_columns,
        scale_rows,
    )


def _lut_b_scale_grid(args: QuantizationArgs) -> tuple[int, int]:
    block_n, block_k, _, _, _, scale_rows = _lut_b_scale_geometry(args)
    scale_k = (args.sub_block_structure or args.block_structure)[1]
    return scale_rows, block_k // scale_k


def _scale_exponents_to_tile(
    exponents: torch.Tensor, args: QuantizationArgs
) -> torch.Tensor:
    """Expand per-scale exponents to one exponent for every value in each tile."""
    block_n, block_k, scale_n, scale_k, scale_count, _ = _lut_b_scale_geometry(args)
    if scale_count == 1:
        return exponents.reshape(-1, 1).expand(-1, block_n * block_k)

    scale_rows, scale_columns = _lut_b_scale_grid(args)
    return (
        exponents.reshape(-1, scale_rows, scale_columns, 1, 1)
        .expand(-1, scale_rows, scale_columns, scale_n, scale_k)
        .permute(0, 1, 3, 2, 4)
        .reshape(-1, block_n * block_k)
    )


def _lut_b_scale_factors(
    exponents: torch.Tensor, args: QuantizationArgs
) -> torch.Tensor:
    return torch.exp2(_scale_exponents_to_tile(exponents, args).to(torch.float32))


def _normalize_lut_b_tiles(
    tiles: torch.Tensor, exponents: torch.Tensor, args: QuantizationArgs
) -> torch.Tensor:
    _, _, _, _, scale_count, _ = _lut_b_scale_geometry(args)
    if scale_count == 1:
        return tiles * torch.exp2(-exponents.to(torch.float32)).reshape(-1, 1)
    return tiles / _lut_b_scale_factors(exponents, args)


def _validate_lut_b_scales(
    scales: torch.Tensor,
    tile_shape: tuple[int, ...],
    device: torch.device,
    args: QuantizationArgs,
) -> None:
    _, _, _, _, scale_count, _ = _lut_b_scale_geometry(args)
    expected_shape = tile_shape if scale_count == 1 else (*tile_shape, scale_count)
    if scales.shape != expected_shape:
        raise ValueError(
            f"LUT-B scale shape must be {expected_shape}, got {scales.shape}"
        )
    if scales.dtype != torch.uint8:
        raise ValueError(f"LUT-B E8M0 scales must use uint8, got {scales.dtype}")
    if scales.device != device:
        raise ValueError("LUT-B weight and scales must be on the same device")
    if scales.device.type != "meta" and torch.any(scales == 0xFF):
        raise ValueError("LUT-B E8M0 scale byte 255 is reserved for NaN")


def _assign_indices(values: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    boundaries = ((centers[:, :-1] + centers[:, 1:]) * 0.5).contiguous()
    return torch.searchsorted(boundaries, values.contiguous()).to(torch.int64)


def _validate_codebook_shape(
    codebooks: torch.Tensor,
    tile_shape: tuple[int, ...],
    args: QuantizationArgs,
) -> None:
    expected_shape = (*tile_shape, 1 << args.num_bits)
    if codebooks.shape != expected_shape:
        raise ValueError(
            f"LUT-B codebook shape must be {expected_shape}, got {codebooks.shape}"
        )


@torch.no_grad()
def quantize_lut_b(
    weight: torch.Tensor,
    args: QuantizationArgs,
    codebooks: torch.Tensor,
    scales: torch.Tensor,
    *,
    max_tiles_per_chunk: int = LUT_B_MAX_TILES_PER_CHUNK,
) -> torch.Tensor:
    """Encode ``weight`` using already-fitted LUT-B codebooks and scales."""
    block_n, block_k = args.block_structure
    packed_tile_bytes = block_n * block_k * args.num_bits // 8
    _, _, _, _, scale_count, _ = _lut_b_scale_geometry(args)
    leading_shape, rows, columns = _validate_weight(weight, args)
    row_tiles = rows // block_n
    column_tiles = columns // block_k
    tile_shape = (*leading_shape, row_tiles, column_tiles)

    if max_tiles_per_chunk <= 0:
        raise ValueError("max_tiles_per_chunk must be positive")
    if codebooks.device != weight.device:
        raise ValueError("LUT-B weight and codebooks must be on the same device")
    if codebooks.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"LUT-B codebooks must use float8_e4m3fn, got {codebooks.dtype}"
        )
    _validate_codebook_shape(codebooks, tile_shape, args)
    _validate_lut_b_scales(scales, tile_shape, weight.device, args)

    packed = torch.empty(
        *tile_shape,
        packed_tile_bytes,
        dtype=torch.uint8,
        device=weight.device,
    )
    if weight.device.type == "meta":
        return packed

    tiles = _weight_to_tiles(weight, args)
    flat_codebooks = codebooks.reshape(-1, 1 << args.num_bits)
    flat_scales = scales.reshape(-1, scale_count).to(torch.int32)
    flat_packed = packed.reshape(-1, packed_tile_bytes)

    for start in range(0, tiles.shape[0], max_tiles_per_chunk):
        end = min(start + max_tiles_per_chunk, tiles.shape[0])
        raw_values = tiles[start:end].to(torch.float32)
        exponents = flat_scales[start:end] - LUT_B_E8M0_BIAS
        values = _normalize_lut_b_tiles(raw_values, exponents, args)
        centers = flat_codebooks[start:end].to(torch.float32)
        indices = _assign_indices(values, centers).to(torch.uint8)
        flat_packed[start:end] = pack_lut_b_indices(indices, args)

    return packed


@torch.no_grad()
def dequantize_lut_b(
    packed: torch.Tensor,
    codebooks: torch.Tensor,
    args: QuantizationArgs,
    scales: torch.Tensor | None = None,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reconstruct a logical ``[..., N, K]`` weight from LUT-B tensors."""
    block_n, block_k = args.block_structure
    codebook_size = 1 << args.num_bits
    packed_tile_bytes = block_n * block_k * args.num_bits // 8

    if packed.ndim < 3 or packed.shape[-1] != packed_tile_bytes:
        raise ValueError(f"Unexpected packed LUT-B shape {packed.shape}")
    if packed.dtype != torch.uint8:
        raise ValueError(f"Canonical LUT-B indices must use uint8, got {packed.dtype}")
    if packed.device != codebooks.device:
        raise ValueError(
            "LUT-B packed indices and codebooks must be on the same device"
        )

    leading_shape = packed.shape[:-3]
    row_tiles, column_tiles = packed.shape[-3:-1]
    tile_shape = (*leading_shape, row_tiles, column_tiles)
    _, _, _, _, scale_count, _ = _lut_b_scale_geometry(args)
    scale_shape_tail = () if scale_count == 1 else (scale_count,)
    _validate_codebook_shape(codebooks, tile_shape, args)
    if scales is None:
        # Compatibility for callers with unscaled codebooks from the earlier
        # LUT-B representation.
        scales = torch.full(
            (*tile_shape, *scale_shape_tail),
            LUT_B_E8M0_BIAS,
            dtype=torch.uint8,
            device=packed.device,
        )
    _validate_lut_b_scales(scales, tile_shape, packed.device, args)
    if codebooks.dtype != torch.float8_e4m3fn:
        raise ValueError(
            "Canonical LUT-B codebooks must use torch.float8_e4m3fn, "
            f"got {codebooks.dtype}"
        )
    if packed.device.type == "meta":
        return torch.empty(
            *leading_shape,
            row_tiles * block_n,
            column_tiles * block_k,
            dtype=dtype,
            device=packed.device,
        )

    indices = unpack_lut_b_indices(packed, args).reshape(-1, block_n * block_k)
    tile_codebooks = codebooks.reshape(-1, codebook_size).to(torch.float32)
    exponents = scales.reshape(-1, scale_count).to(torch.int32) - LUT_B_E8M0_BIAS
    if scale_count == 1:
        scales_per_tile = torch.exp2(exponents[:, 0].to(torch.float32))
        scaled_codebooks = (tile_codebooks * scales_per_tile[:, None]).to(dtype)
        values = torch.gather(scaled_codebooks, 1, indices.to(torch.int64))
    else:
        values = torch.gather(
            tile_codebooks,
            1,
            indices.to(torch.int64),
        )
        values = (values * _lut_b_scale_factors(exponents, args)).to(dtype)
    values = values.reshape(
        *leading_shape,
        row_tiles,
        column_tiles,
        block_n,
        block_k,
    )
    leading_dims = len(leading_shape)
    return values.permute(
        *range(leading_dims),
        leading_dims,
        leading_dims + 2,
        leading_dims + 1,
        leading_dims + 3,
    ).reshape(
        *leading_shape,
        row_tiles * block_n,
        column_tiles * block_k,
    )


@torch.no_grad()
def fake_quantize_lut_b(
    weight: torch.Tensor,
    args: QuantizationArgs,
    codebooks: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Fake-quantize using already-fitted LUT-B codebooks and scales."""
    packed = quantize_lut_b(weight, args, codebooks, scales)
    return dequantize_lut_b(packed, codebooks, args, scales, dtype=weight.dtype)
