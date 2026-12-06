# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy

import pytest
import torch
from compressed_tensors.modeling.kvcache import (
    KV_CACHE_ATTR,
    QuantizedKVCache,
    initialize_hooked_kv_cache,
    register_key_hook,
    register_value_hook,
)
from compressed_tensors.quantization.lifecycle.apply import apply_quantization_config
from compressed_tensors.quantization.quant_args import (
    QuantizationArgs,
    QuantizationStrategy,
)
from compressed_tensors.quantization.quant_config import (
    QuantizationConfig,
    QuantizationStatus,
)
from transformers import PretrainedConfig


class _FakeCompressedCache:
    """Minimal stateful cache modeling transformers>=5 sparse-attention caches."""

    def __init__(self):
        self.keys = []
        self.values = []
        self.tails = {}
        self.compressed = {}
        self.custom_marker = "wrapped-marker"

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return sum(k.shape[-2] for k in self.keys)

    def update(self, key_states, value_states, layer_idx, **kwargs):
        self.keys.append(key_states)
        self.values.append(value_states)
        return torch.cat(self.keys, dim=-2), torch.cat(self.values, dim=-2)

    def get_compression_tail(self, layer_idx: int, name: str = "indexer"):
        return self.tails.get((layer_idx, name))

    def update_compressed_states(
        self,
        states,
        layer_idx: int,
        attention_mask,
        query_length: int,
        group_size: int = 1,
        name: str = "indexer",
        tail=None,
        groups=None,
    ):
        if tail is not None:
            self.tails[(layer_idx, name)] = tail
        prev = self.compressed.get((layer_idx, name))
        updated = states if prev is None else torch.cat([prev, states], dim=1)
        self.compressed[(layer_idx, name)] = updated
        return updated


class _SparseAttentionModule(torch.nn.Module):
    """Attention module mirroring Qwen4 / DeepSeek-V4 / GLM-5-Next cache usage."""

    def __init__(self, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.last_trace = {}

    def forward(self, key_states, value_states, compressed, tail, cache=None):
        seq_before = cache.get_seq_length(self.layer_idx) if cache is not None else 0
        if cache is not None:
            key_states, value_states = cache.update(
                key_states, value_states, self.layer_idx
            )

        # Post-update indexer/compressor access (crashed when update() cleared cache)
        prev_tail = (
            cache.get_compression_tail(self.layer_idx) if cache is not None else None
        )
        prev_comp_tail = (
            cache.get_compression_tail(self.layer_idx, name="compressor")
            if cache is not None
            else None
        )
        if cache is not None:
            compressed_out = cache.update_compressed_states(
                compressed,
                self.layer_idx,
                attention_mask=None,
                query_length=key_states.shape[-2],
                tail=tail,
            )
            marker = getattr(cache, "custom_marker", None)
        else:
            compressed_out = compressed
            marker = None

        self.last_trace = {
            "seq_before": seq_before,
            "prev_tail": prev_tail,
            "prev_comp_tail": prev_comp_tail,
            "compressed_out": compressed_out,
            "marker": marker,
        }
        return key_states, value_states, compressed_out


class _ParentModel(torch.nn.Module):
    def __init__(self, attn: torch.nn.Module):
        super().__init__()
        self.attn = attn
        self.config = PretrainedConfig()


def test_calibration_uncached_sparse_attention_methods():
    parent = _ParentModel(_SparseAttentionModule(layer_idx=1))
    initialize_hooked_kv_cache(parent, parent.attn)

    hook_calls = {"k": 0, "v": 0}

    def k_hook(_module, states):
        hook_calls["k"] += 1
        return states

    def v_hook(_module, states):
        hook_calls["v"] += 1
        return states

    register_key_hook(parent.attn, k_hook)
    register_value_hook(parent.attn, v_hook)

    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    comp = torch.randn(1, 2, 8)
    tail = torch.randn(1, 8)

    # Calibration passes cache=None; hook injects QuantizedKVCache
    k_out, v_out, comp_out = parent.attn(k, v, comp, tail, cache=None)

    assert hook_calls == {"k": 1, "v": 1}
    assert torch.equal(k_out, k)
    assert torch.equal(v_out, v)
    assert torch.equal(comp_out, comp)
    assert parent.attn.last_trace["seq_before"] == 0
    assert parent.attn.last_trace["prev_tail"] is None
    assert parent.attn.last_trace["prev_comp_tail"] is None
    assert parent.attn.last_trace["marker"] is None
    assert getattr(parent.attn, KV_CACHE_ATTR).past_key_values is None

    # Keyword `states=` argument also mirrors no-op behavior when uncached
    qkv: QuantizedKVCache = getattr(parent.attn, KV_CACHE_ATTR)
    assert torch.equal(qkv.update_compressed_states(states=comp, layer_idx=1), comp)


def test_cached_forward_preserves_wrapped_cache_after_update_and_clears_after_forward():
    parent = _ParentModel(_SparseAttentionModule(layer_idx=0))
    initialize_hooked_kv_cache(parent, parent.attn)
    real_cache = _FakeCompressedCache()

    # Step 1: prefill
    k1 = torch.randn(1, 2, 4, 8)
    v1 = torch.randn(1, 2, 4, 8)
    comp1 = torch.randn(1, 1, 8)
    tail1 = torch.randn(1, 8)

    k_out1, v_out1, comp_out1 = parent.attn(k1, v1, comp1, tail1, cache=real_cache)

    assert torch.equal(k_out1, k1)
    assert torch.equal(v_out1, v1)
    assert torch.equal(comp_out1, comp1)
    assert parent.attn.last_trace["seq_before"] == 0
    assert parent.attn.last_trace["prev_tail"] is None
    assert parent.attn.last_trace["marker"] == "wrapped-marker"
    # Post-hook clears weakref once forward completes
    assert getattr(parent.attn, KV_CACHE_ATTR).past_key_values is None

    # Step 2: decode — must observe prefill seq_length, tail, and compressed states
    k2 = torch.randn(1, 2, 1, 8)
    v2 = torch.randn(1, 2, 1, 8)
    comp2 = torch.randn(1, 1, 8)
    tail2 = torch.randn(1, 8)

    k_out2, v_out2, comp_out2 = parent.attn(k2, v2, comp2, tail2, cache=real_cache)

    assert torch.equal(k_out2, torch.cat([k1, k2], dim=-2))
    assert torch.equal(v_out2, torch.cat([v1, v2], dim=-2))
    assert torch.equal(comp_out2, torch.cat([comp1, comp2], dim=1))
    assert parent.attn.last_trace["seq_before"] == 4
    assert torch.equal(parent.attn.last_trace["prev_tail"], tail1)
    assert parent.attn.last_trace["marker"] == "wrapped-marker"
    assert getattr(parent.attn, KV_CACHE_ATTR).past_key_values is None

    # Step 3: subsequent uncached call must not leak state from previous real_cache
    parent.attn(k2, v2, comp2, tail2, cache=None)
    assert parent.attn.last_trace["seq_before"] == 0
    assert parent.attn.last_trace["prev_tail"] is None
    assert parent.attn.last_trace["marker"] is None
    assert getattr(parent.attn, KV_CACHE_ATTR).past_key_values is None


@pytest.mark.parametrize("call_update", [False, True])
def test_post_hook_clears_past_key_values_on_exception(call_update):
    class _FailingAttention(torch.nn.Module):
        def forward(self, key_states, value_states, cache=None):
            if call_update and cache is not None:
                cache.update(key_states, value_states, 0)
            raise RuntimeError("boom inside attention")

    parent = _ParentModel(_FailingAttention())
    initialize_hooked_kv_cache(parent, parent.attn)
    real_cache = _FakeCompressedCache()

    with pytest.raises(RuntimeError, match="boom inside attention"):
        parent.attn(
            torch.randn(1, 2, 2, 4),
            torch.randn(1, 2, 2, 4),
            cache=real_cache,
        )

    assert getattr(parent.attn, KV_CACHE_ATTR).past_key_values is None


def test_wrapped_cache_missing_method_still_raises():
    class _BareCache:
        pass

    qkv = QuantizedKVCache(PretrainedConfig(), torch.nn.Module())
    bare = _BareCache()
    qkv.add_past_key_values(bare)

    assert not hasattr(qkv, "get_compression_tail")
    assert not hasattr(qkv, "update_compressed_states")
    assert not hasattr(qkv, "get_seq_length")

    with pytest.raises(AttributeError):
        qkv.get_compression_tail(0)

    with pytest.raises(AttributeError):
        qkv.update_compressed_states(torch.zeros(1, 1, 4), 0, None, 1)

    with pytest.raises(AttributeError):
        qkv.get_seq_length(0)


def test_qwen4_kv_cache_calibration_and_generation():
    qwen4_mod = pytest.importorskip("transformers.models.qwen4.modeling_qwen4")
    qwen4_cfg_mod = pytest.importorskip("transformers.models.qwen4.configuration_qwen4")

    torch.manual_seed(0)
    cfg = qwen4_cfg_mod.Qwen4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        index_n_heads=2,
        index_head_dim=8,
        index_kv_heads=1,
        index_compress_ratio=4,
        index_token_budget=4,
        hyper_connection_size=2,
        hyper_connection_rank=8,
        ple_layer_idx=0,
        ple_ngram_vocab_size=64,
        ple_num_ngrams=2,
        ple_conv_kernel_dim=4,
    )
    ref_model = qwen4_mod.Qwen4ForCausalLM(cfg).eval()
    hooked_model = copy.deepcopy(ref_model).eval()
    quant_model = copy.deepcopy(ref_model).eval()

    initialize_hooked_kv_cache(hooked_model, hooked_model.model.layers[1].self_attn)

    qa = QuantizationArgs(
        num_bits=8,
        type="float",
        strategy=QuantizationStrategy.TENSOR,
        symmetric=True,
        dynamic=True,
    )
    qcfg = QuantizationConfig(
        config_groups={},
        quantization_status=QuantizationStatus.CALIBRATION,
        kv_cache_scheme=qa,
    )
    apply_quantization_config(quant_model, qcfg)

    prefill_ids = torch.randint(0, 64, (1, 10))
    decode_id = torch.randint(0, 64, (1, 1))

    with torch.no_grad():
        # Calibration (use_cache=False): bit-exact identity + quantized pass
        ref_cal = ref_model(input_ids=prefill_ids, use_cache=False).logits
        hooked_cal = hooked_model(input_ids=prefill_ids, use_cache=False).logits
        assert torch.equal(ref_cal, hooked_cal)

        quant_cal = quant_model(input_ids=prefill_ids, use_cache=False).logits
        assert torch.isfinite(quant_cal).all()
        assert not torch.equal(ref_cal, quant_cal)

        # Generation (use_cache=True): prefill + decode step parity + quantized pass
        ref_pre = ref_model(input_ids=prefill_ids, use_cache=True)
        hooked_pre = hooked_model(input_ids=prefill_ids, use_cache=True)
        assert torch.equal(ref_pre.logits, hooked_pre.logits)

        ref_dec = ref_model(input_ids=decode_id, cache=ref_pre.cache, use_cache=True)
        hooked_dec = hooked_model(
            input_ids=decode_id, cache=hooked_pre.cache, use_cache=True
        )
        assert torch.equal(ref_dec.logits, hooked_dec.logits)

        quant_pre = quant_model(input_ids=prefill_ids, use_cache=True)
        quant_dec = quant_model(
            input_ids=decode_id, cache=quant_pre.cache, use_cache=True
        )
        assert torch.isfinite(quant_dec.logits).all()

    for model in (hooked_model, quant_model):
        kv_cache = getattr(model.model.layers[1].self_attn, KV_CACHE_ATTR)
        assert kv_cache.past_key_values is None
