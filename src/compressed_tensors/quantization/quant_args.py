# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from enum import Enum
from typing import Any

import torch
from compressed_tensors.utils import Aliasable
from compressed_tensors.utils.type import TorchDtype
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)


__all__ = [
    "FP8_E4M3_DATA",
    "FP4_E2M1_DATA",
    "FP6_E2M3_DATA",
    "BFLOAT16_DATA",
    "FLOAT16_DATA",
    "FLOAT32_DATA",
    "FLOAT64_DATA",
    "FloatArgs",
    "QuantizationType",
    "QuantizationStrategy",
    "QuantizationArgs",
    "round_to_quantized_type_args",
    "round_to_quantized_type_dtype",
    "ActivationOrdering",
    "DynamicType",
]


class FloatArgs:
    exponent: int
    mantissa: int
    bits: int | None = None
    max: float | None = None
    min: float | None = None
    dtype: torch.dtype | None = None


class FP4_E2M1_DATA(FloatArgs):
    exponent = 2
    mantissa = 1
    bits = 4
    max = 6.0
    min = -6.0

    @staticmethod
    def cast_to_fp4(x: torch.Tensor) -> torch.Tensor:
        """Round float values to the nearest E2M1 representable value.

        Uses Triton for CUDA/XPU tensors when available, falls back to
        torch.compile for CPU tensors.

        :param x: input tensor to quantize
        :return: input tensor after rounding to fp4 (maintains same dtype)
        """
        from compressed_tensors.quantization.utils.fp4_utils import cast_to_fp4

        return cast_to_fp4(x)


class FP6_E2M3_DATA(FloatArgs):
    exponent = 2
    mantissa = 3
    bits = 6
    max = 7.5
    min = -7.5

    @staticmethod
    def cast_to_fp6(x: torch.Tensor) -> torch.Tensor:
        """Round float values to the nearest E2M3 representable value.

        :param x: input tensor to quantize
        :return: input tensor after rounding to fp6 (maintains same dtype)
        """
        from compressed_tensors.quantization.utils.fp6_utils import cast_to_fp6

        return cast_to_fp6(x)


class FP8_E4M3_DATA(FloatArgs):
    exponent = 4
    mantissa = 3
    bits = 8
    max = torch.finfo(torch.float8_e4m3fn).max
    min = torch.finfo(torch.float8_e4m3fn).min
    dtype = torch.float8_e4m3fn


class BFLOAT16_DATA(FloatArgs):
    exponent = 8
    mantissa = 7


class FLOAT16_DATA(FloatArgs):
    exponent = 5
    mantissa = 10


class FLOAT32_DATA(FloatArgs):
    exponent = 8
    mantissa = 23


class FLOAT64_DATA(FloatArgs):
    exponent = 11
    mantissa = 52


class QuantizationType(str, Enum):
    """
    Enum storing quantization type options
    """

    INT = "int"
    FLOAT = "float"
    CODEBOOK = "codebook"


class QuantizationStrategy(str, Enum):
    """
    Enum storing quantization strategy options
    """

    TENSOR = "tensor"
    CHANNEL = "channel"
    GROUP = "group"
    BLOCK = "block"
    TOKEN = "token"
    TENSOR_GROUP = "tensor_group"
    ATTN_HEAD = "attn_head"


class DynamicType(str, Enum):
    """
    Enum storing potential dynamic types.

    1. If dynamic is True, all quantization parameters are generated on the fly.
    2. If dynamic is False, all quantization parameters generated are static.
    3. If "local" is provided, only local quantization parameters are dynamic.

    Note: "local" requires the TENSOR_GROUP strategy, which currently only
    applies to NVFP4.

    """

    LOCAL = "local"


class ActivationOrdering(Aliasable, str, Enum):
    """
    Activation-ordering options used by GPTQ calibration.

    ``WEIGHT`` orders columns by activation magnitude during calibration without
    changing the checkpoint format. ``STATIC`` is an alias for ``WEIGHT``. The
    former ``GROUP`` and ``DYNAMIC`` options are rejected by :class:`QuantizationArgs`.
    """

    WEIGHT = "weight"
    # aliases
    STATIC = "static"

    # Dynamic activation ordering is deprecated
    GROUP = "group"
    DYNAMIC = "dynamic"

    @staticmethod
    def get_aliases() -> dict[str, str]:
        return {
            "static": "weight",
            "dynamic": "group",
        }


class QuantizationArgs(BaseModel, use_enum_values=True):
    """
    User facing arguments used to define a quantization config for weights or
    activations

    :param num_bits: quantization bit depth
    :param type: representation to quantize to: int, float, or a supported codebook
        format (currently LUT-B)
    :param symmetric: whether or not quantization scale is symmetric about zero-point
    :param strategy: string id determining the scope of scale/zero-point to apply
    :param group_size: group length to use for the group strategy
    :param block_structure: 2d block structure to use for the block strategy; must be
        a list of two ints [rows, cols] like [128, 128].
    :param sub_block_structure: optional 2d sub-block nested inside block_structure.
        For LUT-B, one scale is stored per sub-block; when omitted, there is one scale
        per codebook block.
    :param dynamic: whether quantization parameters are static (False) or computed at
        runtime (True). ``local`` computes local parameters at runtime for supported
        schemes. Defaults to False. Any observer selection or default is handled by
        the higher-level quantization framework.
    :param actorder: activation ordering strategy for GPTQ calibration: ``weight``
        reorders columns by activation magnitude during calibration; ``None`` disables
        activation ordering. The former ``group`` and ``dynamic`` options are removed.
    """

    num_bits: int = 8
    type: QuantizationType = QuantizationType.INT
    symmetric: bool = True
    group_size: int | None = None
    strategy: QuantizationStrategy | None = None
    block_structure: list[int] | None = None
    sub_block_structure: list[int] | None = Field(
        default=None,
        description=(
            "2d sub-block [rows, cols] nested inside block_structure; LUT-B stores "
            "one scale per sub-block."
        ),
        validation_alias=AliasChoices("sub_block_structure", "scale_block_structure"),
    )
    dynamic: DynamicType | bool = False
    actorder: ActivationOrdering | bool | None = None
    scale_dtype: TorchDtype | None = None
    zp_dtype: TorchDtype | None = None
    observer: str | None = Field(
        default=None,
        description=(
            "Name of the observer selected by the higher-level quantization "
            "framework to compute quantization parameters. Compressed-tensors stores "
            "this metadata but does not implement or run observers."
        ),
    )
    observer_kwargs: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Optional arguments for the observer selected by the higher-level "
            "quantization framework. Compressed-tensors stores these values as "
            "configuration metadata."
        ),
    )

    @field_serializer("zp_dtype")
    def serialize_dtype(self, dtype: torch.dtype):
        if self.symmetric:
            return None
        return str(dtype)

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)

        # Omit fields that are None when not explicitly user-specified
        for field in (
            "actorder",
            "block_structure",
            "sub_block_structure",
            "scale_dtype",
        ):
            if data.get(field) is None:
                data.pop(field, None)

        # Omit empty observer_kwargs
        if not data.get("observer_kwargs"):
            data.pop("observer_kwargs", None)

        # Omit observer and zp_dtype when not explicitly user-specified or when None
        for field in ("observer", "zp_dtype"):
            if field not in self.model_fields_set or data.get(field) is None:
                data.pop(field, None)

        return data

    @field_validator("type", mode="before")
    def validate_type(cls, value) -> QuantizationType:
        if isinstance(value, str):
            return QuantizationType(value.lower())

        return value

    @field_validator("group_size", mode="before")
    def validate_group(cls, value) -> int | None:
        if value is None:
            return value

        if value < -1:
            raise ValueError(
                f"Invalid group size {value}. Use group_size > 0 for "
                "strategy='group' and group_size = -1 for 'channel'"
            )

        return value

    @field_validator("block_structure", mode="before")
    def validate_block_structure(cls, value) -> list[int] | None:
        if value is None:
            return value

        error = ValueError(
            f"Invalid block_structure '{value}'. Must be a list of positive ints "
            "[rows, cols]."
        )
        # For backward compatibility, allow string format "2x4", "8x16", etc.
        if isinstance(value, str):
            try:
                value = [int(x) for x in value.split("x")]
            except Exception:
                raise error
        if isinstance(value, (list, tuple)):
            if (
                len(value) != 2
                or not all(isinstance(v, int) for v in value)
                or not all(v > 0 for v in value)
            ):
                raise error
            return list(value)
        raise error

    @field_validator("sub_block_structure", mode="before")
    def validate_sub_block_structure(cls, value) -> list[int] | None:
        if value is None:
            return value

        error = ValueError(
            f"Invalid sub_block_structure '{value}'. Must be a list of positive "
            "ints [rows, cols]."
        )
        if isinstance(value, str):
            try:
                value = [int(x) for x in value.split("x")]
            except Exception:
                raise error
        if isinstance(value, (list, tuple)):
            if (
                len(value) != 2
                or not all(
                    isinstance(v, int) and not isinstance(v, bool) for v in value
                )
                or not all(v > 0 for v in value)
            ):
                raise error
            return list(value)
        raise error

    @field_validator("strategy", mode="before")
    def validate_strategy(cls, value) -> QuantizationStrategy | None:
        if isinstance(value, str):
            return QuantizationStrategy(value.lower())

        return value

    @field_validator("actorder", mode="before")
    def validate_actorder(cls, value) -> ActivationOrdering | None:
        if isinstance(value, bool):
            if value:
                raise ValueError(
                    "actorder=True previously mapped to ActivationOrdering.GROUP, "
                    "which has been removed. Consider using actorder='weight' instead."
                )
            return None

        if isinstance(value, str):
            if value.lower() in ("group", "dynamic"):
                raise ValueError(
                    f"actorder='{value}' has been removed. "
                    "Consider using actorder='weight' or actorder=None instead."
                )

        return value

    @field_validator("dynamic", mode="before")
    def validate_dynamic(cls, value) -> DynamicType | bool:
        if isinstance(value, str):
            return DynamicType(value.lower())
        return value

    @model_validator(mode="after")
    def validate_model_after(model: "QuantizationArgs") -> "QuantizationArgs":
        # Capture which fields the user explicitly provided before this
        # validator modifies any fields via __setattr__ (which would otherwise
        # expand model_fields_set)
        _user_provided = set(model.model_fields_set)

        # extract user-passed values from dictionary
        strategy = model.strategy
        group_size = model.group_size
        block_structure = model.block_structure
        sub_block_structure = model.sub_block_structure
        # commenting for linting, what should we do with this?
        # actorder = model.actorder
        dynamic = model.dynamic
        zp_dtype = model.zp_dtype

        # infer strategy
        if strategy is None:
            if group_size is None:
                strategy = QuantizationStrategy.TENSOR
            elif group_size > 0:
                strategy = QuantizationStrategy.GROUP
            elif group_size == -1:
                strategy = QuantizationStrategy.CHANNEL
            else:
                raise ValueError(
                    f"Invalid group size {group_size}. Use group_size > 0 for "
                    "strategy='group' and group_size = -1 for 'channel'"
                )

        # validate token strategy
        if strategy == QuantizationStrategy.TOKEN and not dynamic:
            raise ValueError(
                "Cannot perform static token quantization, please use `dynamic=True`"
            )

        # validate group strategy
        if strategy in (QuantizationStrategy.GROUP, QuantizationStrategy.TENSOR_GROUP):
            if group_size is None or group_size <= 0:
                raise ValueError(
                    f"strategy {strategy} requires group_size to be "
                    "set to a positive value"
                )
        if (
            group_size is not None
            and group_size > 0
            and strategy
            not in (QuantizationStrategy.GROUP, QuantizationStrategy.TENSOR_GROUP)
        ):
            raise ValueError("group_size requires strategy to be set to 'group'")

        # validate block strategy
        has_block_strategy = strategy == QuantizationStrategy.BLOCK
        has_block_structure = block_structure is not None
        if has_block_strategy and not has_block_structure:
            raise ValueError(f"Block strategy requires block structure\n{model}")
        if has_block_structure and not has_block_strategy:
            raise ValueError(f"Block structure requires block strategy\n{model}")

        if sub_block_structure is not None and model.type != QuantizationType.CODEBOOK:
            raise ValueError("sub_block_structure is only supported for LUT-B")
        # validate dynamic quantization
        if dynamic:
            supported_strategies = (
                QuantizationStrategy.TOKEN,
                QuantizationStrategy.TENSOR,
                QuantizationStrategy.TENSOR_GROUP,
                QuantizationStrategy.GROUP,
            )
            if strategy not in supported_strategies:
                raise ValueError(
                    f"One of {supported_strategies} must be used for dynamic quant."
                )

            if (
                dynamic == DynamicType.LOCAL
                and strategy != QuantizationStrategy.TENSOR_GROUP
            ):
                raise ValueError("local is only supported for strategy tensor_group")

        if model.type == QuantizationType.CODEBOOK:
            if not model.symmetric:
                raise ValueError("Codebook quantization must be symmetric")
            zp_dtype = None
        elif zp_dtype is None:
            if model.num_bits in (4, 6) and model.type == QuantizationType.FLOAT:
                zp_dtype = FP8_E4M3_DATA.dtype
            else:
                zp_dtype = model.pytorch_dtype()

        # write back modified values
        model.strategy = strategy
        model.zp_dtype = zp_dtype

        # Restore model_fields_set to only the fields explicitly provided by the user,
        # undoing any additions made by the __setattr__ calls above. This ensures
        # that inferred fields (zp_dtype, strategy) are not mistakenly treated as
        # user-specified during serialization.
        object.__setattr__(model, "__pydantic_fields_set__", _user_provided)

        return model

    def pytorch_dtype(self) -> torch.dtype:
        if self.type == QuantizationType.FLOAT:
            if self.num_bits == 8:
                return FP8_E4M3_DATA.dtype
            else:
                raise NotImplementedError("Only num_bits in (8) are supported")
        elif self.type == QuantizationType.INT:
            if self.num_bits <= 8:
                return torch.int8
            elif self.num_bits <= 16:
                return torch.int16
            else:
                return torch.int32
        elif self.type == QuantizationType.CODEBOOK:
            if self.num_bits == 3:
                return torch.uint8
            else:
                raise NotImplementedError("Only num_bits in (3) are supported")
        else:
            raise ValueError(f"Invalid quantization type {self.type}")

    model_config = ConfigDict(extra="forbid")


def _clamp_to_range(
    tensor: torch.Tensor, low: float | int, high: float | int
) -> torch.Tensor:
    """
    Clamps ``tensor`` to ``[low, high]``, skipping any bound that lies outside
    the range of ``tensor.dtype``. Such a bound cannot clip a finite value, and
    passing it to ``torch.clamp`` raises an overflow error on CPU (for example a
    float32 bound on a bfloat16 tensor).
    """
    if torch.is_floating_point(tensor):
        tensor_info = torch.finfo(tensor.dtype)
        low = low if low >= tensor_info.min else None
        high = high if high <= tensor_info.max else None
        if low is None and high is None:
            return tensor
    return torch.clamp(tensor, low, high)


def _float_dtype_represents_int_bounds(dtype: torch.dtype, low: int, high: int) -> bool:
    finfo = torch.finfo(dtype)
    if low < finfo.min or high > finfo.max:
        return False
    # For binary floats with eps = 2**(-(p - 1)), every integer in
    # [-2**p, 2**p] is exactly representable.
    exact_int_limit = int(2.0 / finfo.eps)
    return abs(low) <= exact_int_limit and abs(high) <= exact_int_limit


def _clamp_float_dtype_for_int_bounds(
    src_dtype: torch.dtype, low: int, high: int
) -> torch.dtype:
    if _float_dtype_represents_int_bounds(src_dtype, low, high):
        return src_dtype
    if _float_dtype_represents_int_bounds(torch.float32, low, high):
        return torch.float32
    return torch.float64


def round_to_quantized_type_dtype(
    tensor: torch.Tensor,
    dtype: torch.dtype,
    cast_to_original_dtype: bool = True,
) -> torch.Tensor:
    """
    Rounds an input tensor to the nearest quantized representation given a dtype.
    The original dtype is kept post-rounding.

    :param tensor: tensor to round
    :param dtype: dtype to use for rounding
    :param cast_to_original_dtype: whether or not we cast the rounded tensor to
        the original dtype
    :return: rounded tensor
    """
    original_dtype = tensor.dtype
    if torch.is_floating_point(torch.tensor([], dtype=dtype)):
        finfo = torch.finfo(dtype)
        work = tensor
        if torch.is_floating_point(work):
            src_finfo = torch.finfo(work.dtype)
            if src_finfo.eps > finfo.eps and (
                finfo.min > src_finfo.min or finfo.max < src_finfo.max
            ):
                # Target bounds have higher precision than work.dtype (e.g.
                # clamping bfloat16 to float16 max 65504 rounds up to 65536).
                work = work.to(torch.float32)
        clamped = _clamp_to_range(work, finfo.min, finfo.max)
        rounded = clamped.to(dtype)
    else:
        iinfo = torch.iinfo(dtype)
        low, high = iinfo.min, iinfo.max
        work = tensor
        if torch.is_floating_point(work):
            work_dtype = _clamp_float_dtype_for_int_bounds(work.dtype, low, high)
            if work_dtype != work.dtype:
                work = work.to(work_dtype)
            # float64(2**63 - 1) rounds up to 2**63; step down by 1 ULP so the
            # clamped value stays within [iinfo.min, iinfo.max].
            if work.dtype == torch.float64 and int(float(high)) > high:
                high = math.nextafter(float(high), 0.0)
        clamped = _clamp_to_range(work, low, high)
        rounded = torch.round(clamped).to(dtype)

    if cast_to_original_dtype:
        return rounded.to(original_dtype)
    return rounded


def round_to_quantized_type_args(
    tensor: torch.Tensor,
    args: QuantizationArgs,
    min: torch.Tensor,
    max: torch.Tensor,
    cast_to_original_dtype: bool = True,
) -> torch.Tensor:
    """
    Rounds an input tensor to the nearest quantized representation given
    quantization args. The original dtype is kept post-rounding.

    :param tensor: tensor to round
    :param args: quantization args to use for rounding
    :param min: min value to use for clamping
    :param max: max value to use for clamping
    :param cast_to_original_dtype: whether or not we cast the rounded tensor to
        the original dtype
    :return: rounded tensor
    """

    original_dtype = tensor.dtype
    tensor = torch.clamp(tensor, min, max)
    if args.type == QuantizationType.FLOAT:
        if args.num_bits == 8:
            rounded = tensor.to(FP8_E4M3_DATA.dtype)
        elif args.num_bits == 6:
            rounded = FP6_E2M3_DATA.cast_to_fp6(tensor)
        elif args.num_bits == 4:
            rounded = FP4_E2M1_DATA.cast_to_fp4(tensor)
        else:
            raise NotImplementedError("Only num_bits in (4, 6, 8) are supported")
    elif args.type == QuantizationType.INT:
        rounded = torch.round(tensor)
    else:
        raise ValueError(f"Invalid quantization type {args.type}")

    if cast_to_original_dtype:
        return rounded.to(original_dtype)
    return rounded
