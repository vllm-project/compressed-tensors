# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from compressed_tensors.modeling.kvcache import (
    QuantizedKVCache,
    _kv_cache_attention_hook,
    initialize_hooked_kv_cache,
    register_key_hook,
)
from transformers import DynamicCache, PretrainedConfig


def _make_qkv_cache():
    # QuantizedKVCache only needs a config and a (weakly referenced) attn module.
    attn_module = torch.nn.Module()
    return QuantizedKVCache(PretrainedConfig(), attn_module)


def test_structural_read_delegates_to_wrapped_cache():
    # transformers>=5 models (e.g. DiffusionGemma's decoder) read the cache
    # structurally via `past_key_values.layers[i].keys` instead of `update()`.
    # The wrapper must delegate such reads to the real cache instead of raising.
    real = DynamicCache()
    key = torch.ones(1, 1, 2, 4)
    value = torch.zeros(1, 1, 2, 4)
    real.update(key, value, 0)

    qkv = _make_qkv_cache()
    qkv.add_past_key_values(real)

    # structural attribute access resolves through to the wrapped cache
    assert qkv.layers is real.layers
    assert torch.equal(qkv.layers[0].keys, key)
    assert torch.equal(qkv.layers[0].values, value)


def test_genuinely_missing_attribute_still_raises():
    real = DynamicCache()
    real.update(torch.ones(1, 1, 1, 4), torch.ones(1, 1, 1, 4), 0)

    qkv = _make_qkv_cache()
    qkv.add_past_key_values(real)

    with pytest.raises(AttributeError):
        getattr(qkv, "this_attr_does_not_exist_anywhere")


def test_hook_replaces_cache_kwarg():
    class Attn(torch.nn.Module):
        def forward(self, hidden_states, cache=None):
            return hidden_states

    class Parent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attn()

        @property
        def config(self):
            return self

        def get_text_config(self, decoder=False):
            return self

    class _Cache:
        pass

    parent = Parent()
    initialize_hooked_kv_cache(parent, parent.attn)
    sentinel = _Cache()

    _args, kwargs = _kv_cache_attention_hook(parent.attn, (), {"cache": sentinel})
    assert kwargs["cache"] is parent.attn.kv_cache
    assert parent.attn.kv_cache.past_key_values() is sentinel


@pytest.mark.parametrize("use_cache", [False, True])
def test_hook_replaces_positional_cache(use_cache):
    class Attn(torch.nn.Module):
        def forward(self, key, value, past_key_values=None):
            return past_key_values.update(key, value, 0)

    parent = torch.nn.Module()
    parent.config = PretrainedConfig()
    parent.attn = Attn()
    initialize_hooked_kv_cache(parent, parent.attn)
    register_key_hook(parent.attn, lambda _, key: key + 1)

    real = DynamicCache() if use_cache else None
    key = torch.ones(1, 1, 2, 4)
    value = torch.zeros_like(key)
    keys, values = parent.attn(key, value, real)

    assert torch.equal(keys, key + 1)
    assert torch.equal(values, value)
    if use_cache:
        assert torch.equal(real.layers[0].keys, keys)
        assert torch.equal(real.layers[0].values, values)


def test_missing_attribute_raises_when_no_cache_attached():
    qkv = _make_qkv_cache()  # past_key_values is None
    with pytest.raises(AttributeError):
        getattr(qkv, "layers")
