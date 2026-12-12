# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import numbers

import torch
from compressed_tensors.modeling import (
    IMPL_ATTR,
    KV_CACHE_ATTR,
    QuantizedAttentionImpl,
    QuantizedKVCache,
    get_kv_cache_kwarg_name,
)
from compressed_tensors.offload import (
    disable_onloading,
    get_offloaded_device,
    unwrap_offload_forward,
)
from compressed_tensors.quantization import (
    DynamicType,
    QuantizationArgs,
    QuantizationMetadata,
    QuantizationScheme,
    QuantizationStatus,
    QuantizationStrategy,
    QuantizationType,
)
from compressed_tensors.quantization.lifecycle.forward import set_forward_quantized
from compressed_tensors.quantization.utils import is_lut_b_quantization, strategy_cdiv
from compressed_tensors.utils import get_head_dim, get_num_attn_heads, get_num_kv_heads
from compressed_tensors.utils.helpers import deprecated
from loguru import logger
from torch.nn import Module, Parameter


__all__ = [
    "initialize_module_for_quantization",
    "is_attention_module",
    "is_cached_attention_module",
    "initialize_qparams",
    "initialize_attn_qparams",
]

_ATTENTION_PROJECTION_NAMES = (
    "k_proj",
    "v_proj",
    "qkv_proj",
    "kv_b_proj",
    "q_a_proj",
    "kv_proj",
    "q",
)
_KV_CACHE_PROJECTION_NAMES = ("k_proj", "v_proj", "qkv_proj", "kv_b_proj")


def initialize_module_for_quantization(
    module: Module,
    scheme: QuantizationScheme | None = None,
    force_zero_point: bool = True,
):
    """
    Initializes the quantization-parameter tensors for a layer's scheme and installs
    its quantized forward path. Calibration observers are managed by the higher-level
    quantization framework, not attached here.

    Previously initialized quantization parameters that no longer apply to the scheme
    are removed from the module.

    :param module: module to initialize for quantization
    :param scheme: scheme to use for quantization. if None is provided,
        will attempt to use scheme stored in the module under `quantization_scheme`,
        if not provided, the layer will be skipped
    :param force_zero_point: whether to force initialization of a zero point for
        symmetric quantization
    """
    from compressed_tensors.linear.compressed_linear import CompressedLinear  # circ dep

    scheme = scheme or getattr(module, "quantization_scheme", None)
    if scheme is None:
        return

    QuantizationMetadata.clear_all_qparams(module)

    if is_cached_attention_module(module):
        initialize_attn_qparams(module, scheme, force_zero_point)

    elif isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
        with disable_onloading():
            weight = module.weight
        weight_shape, weight_dtype = weight.shape, weight.dtype

        if scheme.input_activations is not None:
            initialize_qparams(
                module,
                "input",
                scheme.input_activations,
                observed_shape=weight_shape[-1:],
                observed_dtype=weight_dtype,
                force_zero_point=force_zero_point,
            )

        if scheme.weights is not None:
            initialize_qparams(
                module,
                "weight",
                scheme.weights,
                observed_shape=weight_shape,
                observed_dtype=weight_dtype,
                force_zero_point=force_zero_point,
            )

        if scheme.output_activations is not None:
            initialize_qparams(
                module,
                "output",
                scheme.output_activations,
                observed_shape=weight_shape[:-1],
                observed_dtype=weight_dtype,
                force_zero_point=force_zero_point,
            )

        # CompressedLinear has its own forward method that handles decompression
        # Don't override it with the quantized forward
        if not isinstance(module, CompressedLinear):
            with unwrap_offload_forward(module):
                set_forward_quantized(module)

    else:
        raise ValueError(f"Quantization of module type {type(module)} is not supported")

    module.quantization_scheme = scheme
    module.quantization_status = QuantizationStatus.INITIALIZED


def _is_attention_module(module: Module) -> bool:
    class_name = type(module).__name__.lower()
    if "attention" not in class_name:
        return False

    with disable_onloading():
        return any(hasattr(module, name) for name in _ATTENTION_PROJECTION_NAMES)


@deprecated("is_cached_attention_module")
def is_attention_module(module: Module) -> bool:
    return _is_attention_module(module)


def is_cached_attention_module(module: Module) -> bool:
    if not _is_attention_module(module):
        return False

    with disable_onloading():
        if not any(hasattr(module, name) for name in _KV_CACHE_PROJECTION_NAMES):
            return False

    try:
        return get_kv_cache_kwarg_name(module) is not None
    except (TypeError, ValueError):
        logger.warning(
            "Unable to inspect an attention module's forward signature; "
            "skipping KV cache quantization for uninspectable modules",
            log_once=True,
        )
        return False


def initialize_qparams(
    module: Module,
    base_name: str,
    quantization_args: QuantizationArgs,
    observed_shape: tuple[int | None, ...],
    observed_dtype: torch.dtype,
    force_zero_point: bool = True,
):
    """
    Allocate quantization-parameter tensors for a given basename according to the
    passed quantization args. The shape and dtype of the weight or activation must also
    be provided. This function initializes storage; it does not fit static parameters.

    Static affine schemes receive scale and, when applicable, zero-point storage.
    Dynamic affine schemes may skip some or all parameter storage. LUT-B receives
    placeholder codebook and scale tensors; its scale tensor uses the reserved 0xFF
    byte until populated. A higher-level codebook observer must fit and populate both
    tensors before quantization or compression.

    :param module: module to register qparams to
    :param base_name: base name of qparams, for example "input", "weight", "k", "v"
    :param quantization_args: arguments for quantization
    :param observed_shape: last (right-most) known dimensions of the observed weight/act
    :param observed_dtype: dtype of the weight or activation
    :param force_zero_point: force the zero_point parameter to be initialized
    """
    strategy = quantization_args.strategy
    dynamic = quantization_args.dynamic
    device = get_offloaded_device(module)
    if device == "disk":
        device = torch.device("cpu")

    # Skip all initialization for fully dynamic quantization
    if dynamic is True:
        return

    if quantization_args.type == QuantizationType.CODEBOOK:
        # Allocate format-shaped qparam slots. LLMC observers fit and populate these;
        # CT only defines their dtype and checkpoint shape.
        if not is_lut_b_quantization(quantization_args):
            raise ValueError(
                "Codebook qparam initialization currently supports canonical LUT-B "
                "arguments only"
            )
        block_n, block_k = quantization_args.block_structure
        sub_block_n, sub_block_k = (
            quantization_args.sub_block_structure or quantization_args.block_structure
        )
        rows, columns = observed_shape[-2:]
        if rows % block_n or columns % block_k:
            raise ValueError(
                "LUT-B weight dimensions must be divisible by block_structure; "
                f"got ({rows}, {columns}) and ({block_n}, {block_k})"
            )
        tile_shape = (rows // block_n, columns // block_k)
        scale_count = (block_n // sub_block_n) * (block_k // sub_block_k)
        scale_shape = tile_shape if scale_count == 1 else (*tile_shape, scale_count)
        module.register_parameter(
            f"{base_name}_codebook",
            Parameter(
                torch.zeros(
                    *tile_shape,
                    1 << quantization_args.num_bits,
                    dtype=torch.float8_e4m3fn,
                    device=device,
                ),
                requires_grad=False,
            ),
        )
        module.register_parameter(
            f"{base_name}_scale",
            Parameter(
                torch.full(
                    scale_shape,
                    0xFF,
                    dtype=torch.uint8,
                    device=device,
                ),
                requires_grad=False,
            ),
        )
        return

    # 0. Create global scale for tensor-group quantization
    if strategy == QuantizationStrategy.TENSOR_GROUP:
        init_global_scale = Parameter(
            torch.empty(1, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        module.register_parameter(f"{base_name}_global_scale", init_global_scale)

    # Skip scale/zp initialization for locally dynamic quantization
    if dynamic == DynamicType.LOCAL:
        return

    # 1. Infer expected scale/zp shape
    if strategy == QuantizationStrategy.TENSOR:
        expected_shape = (1,)

    elif strategy == QuantizationStrategy.TOKEN:
        raise ValueError("Cannot perform static token quantization")

    elif strategy == QuantizationStrategy.CHANNEL:
        if len(observed_shape) < 2:
            raise ValueError("Channel quant requires at least 2 observed dimensions")

        expected_shape = (observed_shape[-2], 1)

    elif strategy in (QuantizationStrategy.GROUP, QuantizationStrategy.TENSOR_GROUP):
        assert quantization_args.group_size is not None
        if len(observed_shape) < 1:
            raise ValueError("Group quant requires at least 1 observed dimension")

        group_size = quantization_args.group_size
        num_groups = strategy_cdiv(observed_shape[-1], group_size, strategy)
        expected_shape = (*observed_shape[:-1], num_groups)

    elif strategy == QuantizationStrategy.BLOCK:
        assert quantization_args.block_structure is not None
        if len(observed_shape) < 2:
            raise ValueError("Block quant requires at least 2 observed dimensions")

        block_structure = quantization_args.block_structure

        # NOTE: vllm kernels for block-quantization do not require
        # num_rows to be evenly divisible by block_structure[-2],
        # but num_cols does need to be evenly divisible by block_structure[-1]
        num_rows = math.ceil(observed_shape[-2] / block_structure[-2])
        num_cols = strategy_cdiv(observed_shape[-1], block_structure[-1], strategy)
        expected_shape = (num_rows, num_cols)

    elif strategy == QuantizationStrategy.ATTN_HEAD:
        # (batch_size, num_attention_heads, seq_len, head_dim)
        if len(observed_shape) < 3:
            raise ValueError("Attention quant requires at least 3 observed dimensions")

        expected_shape = (observed_shape[-3], 1, 1)

    else:
        assert False, f"Unknown strategy {strategy}"

    # 2. Identify quantization scale and zp dtype
    scale_dtype = observed_dtype
    if scale_dtype not in [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ]:
        scale_dtype = torch.float16

    # 3. Initializes scale/zp for the module
    init_scale = Parameter(
        torch.empty(expected_shape, dtype=scale_dtype, device=device),
        requires_grad=False,
    )
    module.register_parameter(f"{base_name}_scale", init_scale)

    if force_zero_point or not quantization_args.symmetric:
        init_zero_point = Parameter(
            torch.zeros(
                expected_shape, device=device, dtype=quantization_args.zp_dtype
            ),
            requires_grad=False,
        )
        module.register_parameter(f"{base_name}_zero_point", init_zero_point)


def initialize_attn_qparams(
    module: Module, scheme: QuantizationScheme, force_zero_point: bool
):
    """Initialize attention qparams for the configured query and KV projections."""

    impl: QuantizedAttentionImpl | None = getattr(module, IMPL_ATTR, None)
    kv_cache: QuantizedKVCache | None = getattr(module, KV_CACHE_ATTR, None)

    if impl is None and kv_cache is None:
        raise ValueError(
            f"Attention module has quantization scheme but no {IMPL_ATTR} "
            f"or {KV_CACHE_ATTR} attributes. Please ensure that these "
            "attributes are initialized using `apply_quantization_config`."
        )

    config = _validate_attention_config(module, scheme, kv_cache.config)
    num_attn_heads = get_num_attn_heads(config)
    num_kv_heads = get_num_kv_heads(config)
    head_dim = get_head_dim(config)

    # (batch_size, num_heads, slen, head_dim)
    q_observed_shape = (num_attn_heads, None, head_dim)
    kv_observed_shape = (num_kv_heads, None, head_dim)
    observed_dtype = next(module.parameters()).dtype

    if impl is not None:
        initialize_qparams(
            module,
            "q",
            scheme.input_activations,
            observed_shape=q_observed_shape,
            observed_dtype=observed_dtype,
            force_zero_point=force_zero_point,
        )

    if kv_cache is not None:
        initialize_qparams(
            module,
            "k",
            scheme.input_activations,
            observed_shape=kv_observed_shape,
            observed_dtype=observed_dtype,
            force_zero_point=force_zero_point,
        )
        initialize_qparams(
            module,
            "v",
            scheme.input_activations,
            observed_shape=kv_observed_shape,
            observed_dtype=observed_dtype,
            force_zero_point=force_zero_point,
        )


def _validate_attention_scheme(scheme: QuantizationScheme):
    if scheme.weights is not None:
        raise ValueError(
            "Cannot apply weight quantization to attention. "
            "Instead, target the (q|k|v)_proj submodule layers of attention"
        )

    if scheme.input_activations is None:
        raise ValueError(
            "Cannot apply attention quantization without specifying input activations"
        )

    if scheme.output_activations is not None:
        raise ValueError("Cannot apply output quantization to attention")

    args = scheme.input_activations
    if args.dynamic is False and args.strategy in (
        QuantizationStrategy.GROUP,
        QuantizationStrategy.TENSOR_GROUP,
    ):
        raise ValueError(
            "Static group quantization is not supported for attention or the KV "
            "cache; use tensor, attn_head, or dynamic quantization"
        )


def _get_layer_config(config, module: Module):
    """Resolve the config of the attention module's owning decoder layer."""
    if not getattr(config, "is_heterogeneous", False):
        return config
    index = getattr(module, "layer_idx", None)
    layers = config.per_layer_config
    if (
        not isinstance(index, numbers.Integral)
        or isinstance(index, bool)
        or not 0 <= index < len(layers)
    ):
        raise ValueError(
            f"Cannot initialize attention quantization for {type(module).__name__}: "
            f"layer_idx ({index!r}) must select one of {len(layers)} layer configs "
            f"for per-layer attributes {sorted(config.per_layer_attributes)}"
        )
    return layers[int(index)]


def _validate_attention_config(module: Module, scheme: QuantizationScheme, owner):
    """Check geometry before application mutates any attention modules."""
    _validate_attention_scheme(scheme)
    config = _get_layer_config(owner, module)
    args = scheme.input_activations
    dim = getattr(module, "head_dim", None)
    projected = getattr(getattr(module, "k_proj", None), "out_features", None)
    if (
        args.strategy == QuantizationStrategy.ATTN_HEAD
        and args.dynamic is False
        and isinstance(dim, int)
        and dim > 0
        and isinstance(projected, int)
        and projected % dim == 0
        and projected // dim != get_num_kv_heads(config)
    ):
        message = (
            f"attn_head quantization of {type(module).__name__} uses "
            f"{get_num_kv_heads(config)} KV heads from the config, but k_proj "
            f"projects to {projected // dim} heads of size {dim}"
        )
        if getattr(owner, "is_heterogeneous", False):
            raise ValueError(message)
        # Preserve homogeneous models whose attention is hooked with a different
        # decoder config, such as the Idefics2 perceiver.
        logger.warning(message, log_once=True)
    if args.strategy in (
        QuantizationStrategy.GROUP,
        QuantizationStrategy.TENSOR_GROUP,
    ):
        head_dim = get_head_dim(config)
        if isinstance(head_dim, int) and (dim is None or dim == head_dim):
            if head_dim % args.group_size:
                raise ValueError(
                    f"group_size ({args.group_size}) must divide this attention "
                    f"layer's head_dim ({head_dim})"
                )
    return config
