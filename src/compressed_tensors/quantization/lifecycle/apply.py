# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import OrderedDict
from copy import deepcopy

import torch
import torch.distributed as dist
from compressed_tensors.distributed import is_distributed
from compressed_tensors.modeling import (
    initialize_hooked_attention,
    initialize_hooked_kv_cache,
)
from compressed_tensors.offload import update_offload_parameter
from compressed_tensors.quantization.lifecycle.initialize import (
    _validate_attention_config,
    initialize_module_for_quantization,
    is_cached_attention_module,
)
from compressed_tensors.quantization.quant_args import QuantizationArgs
from compressed_tensors.quantization.quant_config import (
    QuantizationConfig,
    QuantizationStatus,
)
from compressed_tensors.quantization.quant_scheme import QuantizationScheme
from compressed_tensors.quantization.utils import KV_CACHE_TARGETS
from compressed_tensors.utils.match import (
    is_narrow_match,
    match_named_modules,
    match_targets,
)
from compressed_tensors.utils.safetensors_load import get_safetensors_folder
from loguru import logger
from safetensors import safe_open
from torch.nn import Module
from tqdm import tqdm


__all__ = [
    "load_pretrained_quantization_parameters",
    "apply_quantization_config",
]

from compressed_tensors.quantization.utils.helpers import is_module_quantized
from compressed_tensors.utils.safetensors_load import (
    get_quantization_parameter_to_path_mapping,
)


def load_pretrained_quantization_parameters(
    model: Module,
    model_name_or_path: str | None = None,
    load_weight_qparams: bool = False,
):
    """
    Loads affine quantization parameters (scale and zero point) from
    ``model_name_or_path`` into a model that has already been initialized with a
    quantization config. Codebook parameters are not loaded by this helper.

    Input and output parameters are loaded when their schemes are present. Weight
    parameters are loaded only when ``load_weight_qparams`` is True.

    :param model: model to load pretrained quantization parameters to
    :param model_name_or_path: Hugging Face model ID or local folder containing a
        quantized model with affine quantization parameters
    :param load_weight_qparams: whether affine weight scales and zero points should be
        loaded
    """
    model_path = get_safetensors_folder(model_name_or_path)
    mapping = get_quantization_parameter_to_path_mapping(model_path)

    for name, submodule in model.named_modules():
        if not is_module_quantized(submodule):
            continue
        if submodule.quantization_scheme.input_activations is not None:
            base_name = "input"
            _load_quant_args_from_mapping(
                base_name=base_name,
                module_name=name,
                module=submodule,
                mapping=mapping,
            )
        if submodule.quantization_scheme.output_activations is not None:
            base_name = "output"
            _load_quant_args_from_mapping(
                base_name=base_name,
                module_name=name,
                module=submodule,
                mapping=mapping,
            )

        if load_weight_qparams and submodule.quantization_scheme.weights:
            base_name = "weight"
            _load_quant_args_from_mapping(
                base_name=base_name,
                module_name=name,
                module=submodule,
                mapping=mapping,
            )


def apply_quantization_config(
    model: Module,
    config: QuantizationConfig | None,
    run_compressed: bool = False,
    show_progress: bool = True,
    allowed_modules: list[Module] | None = None,
):
    """
    Initializes the model for quantization in-place based on the given config.
    Optionally coverts quantizable modules to compressed_linear modules

    :param model: model to apply quantization config to
    :param config: quantization config
    :param run_compressed: Whether the model will be run in compressed mode or
        decompressed fully on load
    :param show_progress: Whether to show progress bar during quantization
    :param allowed_modules: optional list of module references to restrict
        quantization to; when provided, only matched modules that appear
        in this collection will be quantized
    """
    config = deepcopy(config)
    if config is None:  # see PR #180
        return dict()

    _validate_attention_application(model, config, allowed_modules)

    # force zero points during initialization
    # TODO: remove zero points from initialization
    force_zero_point = config.quantization_status < QuantizationStatus.COMPRESSED

    # apply and initialize kv cache quantization
    if config.kv_cache_scheme is not None:
        _apply_kv_cache_scheme(
            model,
            config.kv_cache_scheme,
            config.quantization_status,
            modules=allowed_modules,
        )

    # build mapping of targets to schemes for easier matching
    # use ordered dict to preserve target ordering in config
    target_to_scheme = OrderedDict()
    for scheme in config.config_groups.values():
        for target in scheme.targets:
            target_to_scheme[target] = scheme

    # mark appropriate layers for quantization by setting their quantization schemes
    matched_modules = [
        (name, module)
        for name, module in match_named_modules(
            model, target_to_scheme, config.ignore, warn_on_fail=True
        )
        if allowed_modules is None or module in allowed_modules
    ]

    for name, module in tqdm(
        matched_modules,
        desc="Applying quantization config",
        disable=(not show_progress),
        position=(dist.get_rank() if is_distributed() else 0),
    ):
        # a module may match multiple scheme targets
        matched_targets = match_targets(name, module, target_to_scheme)
        scheme = _scheme_from_targets(target_to_scheme, matched_targets, name)

        # attention quantization
        if is_cached_attention_module(module) and is_narrow_match(
            model, scheme.targets, name
        ):
            module.quantization_scheme = scheme
            initialize_hooked_attention(model, module)
            initialize_module_for_quantization(
                module, force_zero_point=force_zero_point
            )
            module.quantization_status = config.quantization_status

        # linear quantization
        elif isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            module.quantization_scheme = scheme
            initialize_module_for_quantization(
                module, force_zero_point=force_zero_point
            )
            module.quantization_status = config.quantization_status


def _validate_attention_application(model, config, allowed_modules):
    """Do not silently drop an explicitly requested attention operation."""
    targets = OrderedDict(
        (target, scheme)
        for scheme in config.config_groups.values()
        for target in scheme.targets
    )

    def validate(module, scheme):
        cache = getattr(module, "kv_cache", None)
        owner = (
            cache.config
            if cache is not None
            else model.config.get_text_config(decoder=True)
        )
        _validate_attention_config(module, scheme, owner)

    for name, module in match_named_modules(model, targets, config.ignore):
        if allowed_modules is not None and module not in allowed_modules:
            continue
        scheme = _scheme_from_targets(
            targets, match_targets(name, module, targets), name
        )
        if not is_narrow_match(model, scheme.targets, name):
            continue
        if is_cached_attention_module(module):
            validate(module, scheme)
        elif not isinstance(module, (torch.nn.Linear, torch.nn.Embedding)) and (
            "attention" in type(module).__name__.lower()
            or any(hasattr(module, attr) for attr in ("q_proj", "qkv_proj", "query"))
        ):
            raise ValueError(
                f"Quantization requested for unsupported attention module {name!r}; "
                "target supported modules or explicitly ignore this module"
            )
    if config.kv_cache_scheme is not None:
        scheme = QuantizationScheme(
            targets=KV_CACHE_TARGETS, input_activations=config.kv_cache_scheme
        )
        for module in model.modules():
            if (allowed_modules is None or module in allowed_modules) and (
                is_cached_attention_module(module)
            ):
                validate(module, scheme)


def _apply_kv_cache_scheme(
    model: torch.nn.Module,
    kv_cache_scheme: QuantizationArgs,
    status: QuantizationStatus,
    modules: list[Module] | None = None,
):
    if not kv_cache_scheme.symmetric:
        logger.warning("vLLM does not support asymmetric kv cache quantization")

    # applies and initializes kv cache quantization
    # this step cannot come after attention apply/initialize
    # otherwise it will override the attention qparams
    scheme = QuantizationScheme(
        targets=KV_CACHE_TARGETS.copy(),  # is never read in practice
        input_activations=kv_cache_scheme,
    )
    for submodule in model.modules():
        if modules is not None and submodule not in modules:
            continue
        if is_cached_attention_module(submodule):
            submodule.quantization_scheme = scheme
            initialize_hooked_kv_cache(model, submodule)
            initialize_module_for_quantization(submodule, force_zero_point=False)
            submodule.quantization_status = status


def _load_quant_args_from_mapping(
    base_name: str, module_name: str, module: Module, mapping: dict
):
    # TODO: skip update and just register here, don't do it in initialize
    """
    Loads an affine scale and zero point from a checkpoint into the specified module.
    If the checkpoint has no zero point, a zero tensor is used.

    :param base_name: quantization target name: ``weight``, ``input``, or ``output``
    :param module_name: PyTorch module name to look up in the checkpoint
    :param module: PyTorch module associated with ``module_name``
    :param mapping: mapping from parameter names to checkpoint file paths
    """
    scale_name = f"{base_name}_scale"
    zp_name = f"{base_name}_zero_point"

    state_dict_scale_path = mapping.get(f"{module_name}.{scale_name}", None)
    state_dict_zp_path = mapping.get(f"{module_name}.{zp_name}", None)

    if state_dict_scale_path is not None:
        # module is quantized
        with safe_open(state_dict_scale_path, framework="pt", device="cpu") as f:
            state_dict_scale = f.get_tensor(f"{module_name}.{scale_name}")

        update_offload_parameter(module, scale_name, state_dict_scale)

        if state_dict_zp_path is None:
            # fill in zero point for symmetric quantization
            state_dict_zp = torch.zeros_like(state_dict_scale, device="cpu")
        else:
            with safe_open(state_dict_zp_path, framework="pt", device="cpu") as f:
                state_dict_zp = f.get_tensor(f"{module_name}.{zp_name}")

        update_offload_parameter(module, zp_name, state_dict_zp)


def _scheme_from_targets(
    target_to_scheme: OrderedDict[str, QuantizationScheme],
    targets: list[str],
    name: str,
) -> QuantizationScheme:
    # return the first scheme (the prioritized one,
    # since the order of target_to_scheme matters)
    return target_to_scheme[targets[0]]
