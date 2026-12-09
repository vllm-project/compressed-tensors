# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import os
import re
from collections.abc import Iterable

import torch
from compressed_tensors.utils.match import match_name
from compressed_tensors.utils.safetensors_load import (
    get_checkpoint_files,
    get_safetensors_header,
)


__all__ = [
    "SCALE_PARAM_NAMES",
    "classify_targets",
    "generalize_name",
    "infer_block_size",
    "encode_fp8_scale",
    "encode_fp4_scale",
]

# safetensors dtype strings (as found in the file header) for quantized weights
_FP8_WEIGHT_DTYPES = {"F8_E4M3", "F8_E5M2"}
_FP4_WEIGHT_DTYPES = {"I8", "U8"}  # two packed e2m1 values per byte
# scale param names that different fp8 checkpoints use for the per-block weight scale
SCALE_PARAM_NAMES = ("weight_scale_inv", "scale")
# checkpoint weight scales stored as float8_e8m0fnu (a raw biased exponent byte);
# absent on torch versions that predate the dtype
_E8M0_SCALE_DTYPE = getattr(torch, "float8_e8m0fnu", None)


def classify_targets(
    model_name_or_path: str, ignore: Iterable[str]
) -> tuple[list[str], list[str], set[tuple[int, int] | None]]:
    """
    Read the safetensors headers and bucket every quantized module (a ``.weight``
    that has an accompanying scale) into fp8 vs fp4 targets based on the stored
    weight dtype. Module names are generalized into regex targets by replacing
    numeric indices (layer/expert ids) with ``\\d+`` so the resulting config stays
    compact.

    Additionally infers each fp8 module's quantization granularity from its scale
    shape: ``None`` for a single-element (per-tensor) scale, or a
    ``(block_rows, block_cols)`` size when the scale grid tiles the weight. This
    is the same derivation transformers' dequantizer performs
    (https://github.com/huggingface/transformers/blob/main/src/transformers/integrations/finegrained_fp8.py#L1169-L1182).
    Modules whose scale grid does not resolve to a granularity (e.g. a partial
    edge tile or a per-channel scale) are excluded from the inference.

    Only tensor headers are inspected, never the tensor data, so this stays cheap
    even for multi-hundred-GB checkpoints.

    :returns: ``(fp8 target patterns, fp4 target patterns, inferred fp8 scale
        granularities)``, the last entry collecting one granularity per fp8 module
    so callers can detect mixed-granularity checkpoints
    """
    tensor_infos = _read_tensor_infos(model_name_or_path)

    fp8_patterns: set[str] = set()
    fp4_patterns: set[str] = set()
    granularities: set[tuple[int, int] | None] = set()
    for weight_name, (dtype, shape) in tensor_infos.items():
        if not weight_name.endswith(".weight"):
            continue
        module_name = weight_name[: -len(".weight")]
        scale_name = next(
            (
                f"{module_name}.{param}"
                for param in SCALE_PARAM_NAMES
                if f"{module_name}.{param}" in tensor_infos
            ),
            None,
        )
        if scale_name is None:
            continue  # unquantized weight (e.g. norms), skip
        if any(match_name(module_name, ign) for ign in ignore):
            continue
        if dtype in _FP8_WEIGHT_DTYPES:
            fp8_patterns.add(generalize_name(module_name))
            try:
                granularities.add(infer_block_size(shape, tensor_infos[scale_name][1]))
            except ValueError:
                # grid resolves to no single granularity; leave the decision to
                # the caller (which may know the block size from the config)
                pass
        elif dtype in _FP4_WEIGHT_DTYPES:
            fp4_patterns.add(generalize_name(module_name))

    return sorted(fp8_patterns), sorted(fp4_patterns), granularities


def _read_tensor_infos(
    model_name_or_path: str,
) -> dict[str, tuple[str, list[int]]]:
    """
    Return ``tensor name -> (safetensors dtype string, shape)`` by reading only
    safetensors headers. Local directories are read file-by-file; Hub stubs use
    the metadata API to avoid downloading weights.
    """
    tensor_infos: dict[str, tuple[str, list[int]]] = {}

    if os.path.exists(model_name_or_path):
        for rel_path, path in get_checkpoint_files(model_name_or_path).items():
            if not rel_path.endswith(".safetensors"):
                continue
            for name, info in get_safetensors_header(path).items():
                if name == "__metadata__":
                    continue
                tensor_infos[name] = (info["dtype"], info["shape"])
    else:
        from huggingface_hub import HfApi

        metadata = HfApi().get_safetensors_metadata(model_name_or_path)
        for file_metadata in metadata.files_metadata.values():
            for name, tensor in file_metadata.tensors.items():
                tensor_infos[name] = (tensor.dtype, tensor.shape)

    return tensor_infos


def infer_block_size(
    weight_shape: list[int], scale_shape: list[int]
) -> tuple[int, int] | None:
    """
    Derive an fp8 module's quantization granularity from the shape of its scale,
    the way transformers' dequantizer does: a single-element scale means
    per-tensor quantization (``None``), and a 2d scale grid implies block
    quantization with ``block = weight_shape // scale_shape`` over the last two
    dims (leading expert/batch dims are ignored).

    :raises ValueError: if the scale is neither a single element nor a grid that
        evenly tiles the weight — a partial edge tile (e.g. deepseek's 576-row
        ``kv_a_proj_with_mqa`` under a 128-row block, whose grid is
        ceil-divided) or a per-channel scale cannot be resolved to one block
        size from the shapes alone
    """
    if math.prod(scale_shape) == 1:
        return None  # single-element scale: per-tensor quantization
    if len(scale_shape) < 2:
        raise ValueError(
            f"per-channel fp8 scales (shape {scale_shape}) are not supported"
        )

    rows, cols = weight_shape[-2:]
    scale_rows, scale_cols = scale_shape[-2:]
    if rows % scale_rows or cols % scale_cols:
        raise ValueError(
            f"weight shape {weight_shape} is not evenly tiled by scale grid "
            f"{scale_shape}, so the block size cannot be inferred from shapes"
        )
    return rows // scale_rows, cols // scale_cols


def generalize_name(module_name: str) -> str:
    """Turn a concrete module name into a regex target, replacing numeric indices
    with ``\\d+``, e.g. ``model.layers.3.experts.7.w1`` ->
    ``re:.*layers\\.\\d+\\.experts\\.\\d+\\.w\\d+$``.
    """
    pattern = re.sub(r"\d+", lambda _m: r"\d+", module_name).replace(".", r"\.")
    return f"re:.*{pattern}$"


def encode_fp8_scale(scale: torch.Tensor) -> torch.Tensor:
    """
    The ``float-quantized`` block compressor multiplies the weight by the scale
    directly and has no ``float8_e8m0fnu`` kernel, so UE8M0 scales must be promoted
    to fp32 (a lossless power-of-2 cast). fp32 scales (V3-style) pass through
    unchanged.

    MXFP8 checkpoints also ship E8M0 exponents stored as plain ``uint8`` (one
    biased-exponent byte per block, as in transformers'
    ``finegrained_fp8.py``); those bytes are decoded here rather than passed
    through, since the compressed-tensors convention stores the fp32 multiplier
    itself.
    """
    if _E8M0_SCALE_DTYPE is not None and scale.dtype == _E8M0_SCALE_DTYPE:
        return scale.to(torch.float32)
    if scale.dtype == torch.uint8:
        # the scale is 2 ** (byte - 127), not the byte value itself
        return (scale.to(torch.float32) - 127.0).exp2()
    return scale


def encode_fp4_scale(scale: torch.Tensor) -> torch.Tensor:
    """
    Compressed-tensors' MXFP4 compressor stores weight_scale as the raw E8M0
    biased-exponent byte (uint8) and decodes it as ``2 ** (byte - 127)``. The
    checkpoint's ``float8_e8m0fnu`` scale already holds exactly that byte in its
    bit pattern, so reinterpret rather than value-cast (which would build the wrong
    integer from the float value).
    """
    if _E8M0_SCALE_DTYPE is not None and scale.dtype == _E8M0_SCALE_DTYPE:
        return scale.view(torch.uint8)
    if scale.dtype == torch.uint8:
        return scale
    # float32 scales (V3-style): encode to the nearest E8M0 power of two. The
    # packed weights cannot be requantized to match (unlike transformers, which
    # rounds the scale up and requantizes), so nearest minimizes the dequant
    # error. E8M0 only holds 2**k for k in [-127, 127]: clamp to the smallest
    # positive fp32 normal first so zero/negative scales encode to a finite
    # byte instead of -inf/nan, and note that scales below 2**-126 saturate —
    # a large error, though real weight scales are nowhere near that small.
    scale = scale.clamp(min=torch.finfo(torch.float32).tiny)
    return (
        (torch.log2(scale).round().to(torch.int32) + 127).clamp(0, 255).to(torch.uint8)
    )
