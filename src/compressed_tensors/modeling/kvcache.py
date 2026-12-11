# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
from typing import Any, Callable, Dict, List, Optional, Tuple
from weakref import ReferenceType, ref

from compressed_tensors.modeling.cache_kwargs import get_kv_cache_kwarg_name
from compressed_tensors.quantization.lifecycle.forward import forward_quantize
from compressed_tensors.utils import getattr_chain
from compressed_tensors.utils.internal import InternalModule
from torch import Tensor
from torch.nn import Module
from torch.utils.hooks import RemovableHandle
from transformers import Cache, PretrainedConfig, PreTrainedModel


__all__ = [
    "QuantizedKVCache",
    "initialize_hooked_kv_cache",
    "register_key_hook",
    "register_value_hook",
    "KV_CACHE_ATTR",
]


KV_CACHE_ATTR = "kv_cache"

# During uncached calibration (`use_cache=False`), `_kv_cache_attention_hook`
# injects `QuantizedKVCache` in place of `None` so `cache.update(...)` still
# executes. Sparse-attention indexers/compressors and attention layers guarded
# by `if cache is not None:` then call these Cache methods on the wrapper;
# mirror `cache=None` semantics when no real Cache is wrapped.
_UNCACHED_CACHE_FALLBACKS: Dict[str, Callable[..., Any]] = {
    "get_compression_tail": lambda *args, **kwargs: None,
    "update_compressed_states": lambda states, *args, **kwargs: states,
    "get_seq_length": lambda *args, **kwargs: 0,
}


class QuantizedKVCache(InternalModule):
    """
    QuantizedKVCache module which wraps the functionality of any existing kvcache args.
    Unlike transform Cache instances, this cache is a `torch.nn.Module` which can be
    hooked to trigger transforms and calibration hooks.

    This module works by being registered as a submodule to attention modules via
    `initialize_hooked_kv_cache`, then adding a hook which replaces `past_key_values`
    kwargs with this module. This module adopts the functionality of the replaced cache,
    preserving caching functionality such as sliding window attention, ect.

    :param attn_module: parent attention module
    """

    def __init__(self, config: PretrainedConfig, attn_module: Module):
        super().__init__()
        self.config = config
        self.attn_module = ref(attn_module)  # avoid circular reference
        self.past_key_values: Optional[ReferenceType[Cache]] = None

    def update(self, *args, **kwargs) -> Tuple[Tensor, Tensor]:
        return self(*args, **kwargs)

    def forward(
        self,
        key_states: Tensor,
        value_states: Tensor,
        *args,
        **kwargs,
    ) -> Tuple[Tensor, Tensor]:
        # quantization
        module = self.attn_module()
        quant_args_attr = "quantization_scheme.input_activations"
        quant_args = getattr_chain(module, quant_args_attr, None)
        quant_enabled = getattr(module, "quantization_enabled", True)
        if quant_args is not None and quant_enabled:
            key_states = forward_quantize(module, key_states, "k", quant_args)
            value_states = forward_quantize(module, value_states, "v", quant_args)

        # original cache — keep self.past_key_values alive until the attention
        # post-hook runs so subsequent cache reads/writes within the same
        # forward pass (e.g., sparse-attention indexers/compressors) can still
        # delegate to the wrapped cache
        cache = self.past_key_values() if self.past_key_values is not None else None
        if cache is not None:
            ret = cache.update(key_states, value_states, *args, **kwargs)
        else:
            ret = (key_states, value_states)

        return ret

    def add_past_key_values(self, past_key_values: Optional[Cache]):
        if past_key_values is not None:
            self.past_key_values = ref(past_key_values)
        else:
            self.past_key_values = None

    def clear_past_key_values(self):
        self.past_key_values = None

    def __getattr__(self, name: str) -> Any:
        # During calibration this module replaces the model's `past_key_values`
        # in the attention kwargs (see `_kv_cache_attention_hook`), so the model
        # interacts with this wrapper as if it were the real Cache. Most models
        # only call `update()`, which is handled above. However, transformers>=5
        # models may also read the cache *structurally* -- e.g. DiffusionGemma's
        # decoder fetches the encoder cache via `past_key_values.layers[i].keys`
        # instead of calling `update()` -- or invoke sparse-attention/length
        # Cache methods after `update()`. Delegate to the wrapped Cache when one
        # is attached (preserving 1:1 `hasattr` parity), or fall back to
        # `cache=None` semantics during uncached calibration.
        try:
            return super().__getattr__(name)
        except AttributeError:
            past_key_values = self.__dict__.get("past_key_values")
            cache = past_key_values() if past_key_values is not None else None
            if cache is not None:
                if name != "past_key_values" and hasattr(cache, name):
                    return getattr(cache, name)
            elif name in _UNCACHED_CACHE_FALLBACKS:
                return _UNCACHED_CACHE_FALLBACKS[name]
            raise


# ----- initialize ----- #


def _kv_cache_attention_hook(
    module: Module, args: List[Any], kwargs: Dict[str, Any]
) -> Tuple[List[Any], Dict[str, Any]]:
    """
    Hook which should be called before each quantized attention forward pass.
    This hook dynamically replaces the `past_key_values` kwarg to the attention
    forward function.

    The original kvcache object is assigned to QuantizedKVCache().past_key_values
    as a weakref to maintain original cache functionality and compute savings
    """
    # transformers>=5.24 renamed the attention cache kwarg to `cache`; older
    # versions use `past_key_values` (transformers#39956) or `past_key_value`.
    # Pick whichever the forward signature declares, preferring the newest
    # name (see KV_CACHE_KWARG_NAMES).
    _past_kv_name = get_kv_cache_kwarg_name(module) or "past_key_value"
    past_key_values: Optional[Cache] = kwargs.get(_past_kv_name, None)

    cache: QuantizedKVCache = getattr(module, KV_CACHE_ATTR)
    cache.add_past_key_values(past_key_values)
    kwargs[_past_kv_name] = cache

    return args, kwargs


def _kv_cache_attention_post_hook(
    module: Module, args: Tuple[Any, ...], output: Any
) -> None:
    """
    Hook called after each quantized attention forward pass to clear the
    weakref to the wrapped cache once all attention sub-steps have finished.
    """
    cache: QuantizedKVCache = getattr(module, KV_CACHE_ATTR)
    cache.clear_past_key_values()


def initialize_hooked_kv_cache(model: PreTrainedModel, module: Module):
    """
    Initialize a `QuantizedKVCache` instance attached to attention

    :param model: parent model of attention module
    :param module: attention module to initialize with
    """
    if not hasattr(module, KV_CACHE_ATTR):
        config = model.config.get_text_config(decoder=True)
        module.register_module(KV_CACHE_ATTR, QuantizedKVCache(config, module))
        module.register_forward_pre_hook(_kv_cache_attention_hook, with_kwargs=True)
        module.register_forward_hook(_kv_cache_attention_post_hook, always_call=True)


# ----- hooks ----- #


def register_key_hook(
    module: Module, hook: Callable[[Module, Tensor], Optional[Tensor]]
) -> RemovableHandle:
    """
    Register a hook which takes post-rope key states as an argument and
    returns the modified key states or `None`

    :param module: attention module to add hook to
    :param hook: key hook function
    """
    kv_cache: QuantizedKVCache = getattr(module, KV_CACHE_ATTR)

    def _hook(cache: QuantizedKVCache, args, kwargs):
        bound = inspect.signature(cache.forward).bind(*args, **kwargs)
        value = hook(module, bound.arguments["key_states"])
        if value is not None:
            bound.arguments["key_states"] = value

        return bound.args, bound.kwargs

    return kv_cache.register_forward_pre_hook(_hook, with_kwargs=True)


def register_value_hook(
    module: Module, hook: Callable[[Module, Tensor], Optional[Tensor]]
) -> RemovableHandle:
    """
    Register a hook which takes value states as an argument and
    returns the modified value states or `None`

    :param module: attention module to add hook to
    :param hook: value hook function
    """
    kv_cache: QuantizedKVCache = getattr(module, KV_CACHE_ATTR)

    def _hook(cache: QuantizedKVCache, args, kwargs):
        bound = inspect.signature(cache.forward).bind(*args, **kwargs)
        value = hook(module, bound.arguments["value_states"])
        if value is not None:
            bound.arguments["value_states"] = value

        return bound.args, bound.kwargs

    return kv_cache.register_forward_pre_hook(_hook, with_kwargs=True)
