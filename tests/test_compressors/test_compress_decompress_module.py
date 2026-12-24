# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn as nn
from compressed_tensors.compressors import ModelCompressor
from compressed_tensors.compressors.base import compress_module, decompress_module
from compressed_tensors.config import CompressionFormat
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationConfig,
    QuantizationScheme,
    apply_quantization_config,
    initialize_module_for_quantization,
    preset_name_to_scheme,
)
from compressed_tensors.quantization.utils import is_module_quantized
from compressed_tensors.utils import get_direct_state_dict
from tests.testing_utils import requires_gpu


@requires_gpu
def _run_compress_decompress(
    scheme_name, expected_format, actorder, device, module=None, targets=("Linear",)
):
    # 1. Initialize module for quantization using a preset scheme.
    # Use 256x256 to avoid degenerate scale shapes (e.g. (N,1) for FP8_BLOCK)
    # that trip up block-vs-channel strategy inference in dequantize.
    # Start in bfloat16 so NVFP4 decompression (which returns bfloat16) preserves dtype.
    if module is None:
        module = nn.Linear(256, 256, bias=False)
    module = module.to(dtype=torch.bfloat16, device="cuda")
    scheme = preset_name_to_scheme(scheme_name, list(targets))
    if actorder is not None:
        scheme.weights.actorder = actorder
    initialize_module_for_quantization(module, scheme)

    with torch.no_grad():
        for name, param in list(module.named_parameters()):
            param.fill_(1)

    # Record pre-compression state dict shapes and dtypes.
    # Filter out None entries (e.g. bias=None when bias=False).
    pre_state = {
        name: (tensor.shape, tensor.dtype)
        for name, tensor in get_direct_state_dict(module).items()
        if tensor is not None
    }

    # 2. Compress the module and verify the inferred quantization format.
    compress_module(module)
    assert module.quantization_scheme.format == expected_format

    # 3. Decompress the module and verify shapes and dtypes are restored.
    decompress_module(module)

    post_state_dict = get_direct_state_dict(module)
    for name, tensor in post_state_dict.items():
        if name in pre_state:
            pre_shape, pre_dtype = pre_state[name]
            assert tensor.shape == pre_shape
            assert tensor.dtype == pre_dtype


@pytest.mark.parametrize(
    "scheme_name,expected_format,actorder",
    [
        ("UNQUANTIZED", CompressionFormat.dense, None),
        ("W8A16", CompressionFormat.pack_quantized, None),
        ("W4A16", CompressionFormat.pack_quantized, None),
        ("W4A16_ASYM", CompressionFormat.pack_quantized, None),
        ("W8A8", CompressionFormat.int_quantized, None),
        ("W4A8", CompressionFormat.pack_quantized, None),
        ("W4AFP8", CompressionFormat.naive_quantized, None),
        ("FP8", CompressionFormat.float_quantized, None),
        ("FP8_DYNAMIC", CompressionFormat.float_quantized, None),
        ("FP8_BLOCK", CompressionFormat.float_quantized, None),
        ("NVFP4A16", CompressionFormat.nvfp4_pack_quantized, None),
        ("NVFP4", CompressionFormat.nvfp4_pack_quantized, None),
        ("MXFP6A16", CompressionFormat.mxfp6_pack_quantized, None),
        ("MXFP6A8", CompressionFormat.mxfp6_pack_quantized, None),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "meta", "cuda"])
def test_compress_decompress_module(scheme_name, expected_format, actorder, device):
    _run_compress_decompress(scheme_name, expected_format, actorder, device)


@pytest.mark.parametrize(
    "scheme_name,expected_format",
    [
        ("MXFP4A16", CompressionFormat.mxfp4_pack_quantized),
        ("MXFP4", CompressionFormat.mxfp4_pack_quantized),
        ("MXFP4xFP8", CompressionFormat.mxfp4_pack_quantized),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "meta", "cuda"])
def test_compress_decompress_module_mxfp4(scheme_name, expected_format, device):
    _run_compress_decompress(scheme_name, expected_format, None, device)


@pytest.mark.parametrize(
    "scheme_name,expected_format,actorder",
    [
        ("UNQUANTIZED", CompressionFormat.dense, None),
        ("W8A16", CompressionFormat.pack_quantized, None),
        ("W4A16", CompressionFormat.pack_quantized, None),
        ("W4A16_ASYM", CompressionFormat.pack_quantized, None),
        ("NVFP4A16", CompressionFormat.nvfp4_pack_quantized, None),
        ("MXFP4A16", CompressionFormat.mxfp4_pack_quantized, None),
        ("MXFP6A16", CompressionFormat.mxfp6_pack_quantized, None),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "meta", "cuda"])
def test_compress_decompress_embedding(scheme_name, expected_format, actorder, device):
    # Embeddings are compressed the same way as Linear weights: weight-only
    # (weight-and-activation schemes don't apply since embeddings consume indices).
    module = nn.Embedding(256, 256)
    _run_compress_decompress(
        scheme_name,
        expected_format,
        actorder,
        device,
        module=module,
        targets=("Embedding",),
    )


def test_linear_only_config_leaves_embedding_untouched():
    # Embedding compression is opt-in: a module is only compressed if it has a
    # quantization_scheme attached, which apply_quantization_config does only for
    # matched targets. A Linear-only config must leave embeddings fully untouched.
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(64, 128)
            self.proj = nn.Linear(128, 64, bias=False)

    model = TinyModel()
    embed_weight_before = model.embed.weight.detach().clone()

    config = QuantizationConfig(
        config_groups={
            "group_0": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(num_bits=4, symmetric=True),
            )
        }
    )
    apply_quantization_config(model, config)

    # Only the Linear is targeted; the Embedding gets no scheme.
    assert is_module_quantized(model.proj)
    assert not is_module_quantized(model.embed)
    assert not hasattr(model.embed, "quantization_scheme")

    ModelCompressor.from_pretrained_model(model).compress_model(model)

    # Linear is compressed (weight replaced by packed params)...
    proj_keys = set(get_direct_state_dict(model.proj).keys())
    assert "weight_packed" in proj_keys
    assert "weight" not in proj_keys

    # ...but the Embedding is byte-for-byte unchanged: no packed params, no
    # status attribute, original weight preserved.
    embed_keys = set(get_direct_state_dict(model.embed).keys())
    assert embed_keys == {"weight"}
    assert not hasattr(model.embed, "quantization_status")
    assert torch.equal(model.embed.weight, embed_weight_before)


def test_decompress_module_can_clear_quantization_metadata():
    module = nn.Linear(256, 256, bias=False)
    scheme = preset_name_to_scheme("W8A16", ["Linear"])

    initialize_module_for_quantization(module, scheme)
    module.weight_scale.data.fill_(1)
    module.weight_zero_point.data.zero_()

    compress_module(module)

    assert "weight_packed" in get_direct_state_dict(module)
    assert is_module_quantized(module)

    decompress_module(module, leave_decompressed=False)

    state_dict = get_direct_state_dict(module)
    assert "weight" in state_dict
    assert "weight_packed" not in state_dict
    assert not hasattr(module, "quantization_scheme")
    assert not hasattr(module, "quantization_status")
    assert not hasattr(module.forward, "__wrapped__")


@pytest.mark.parametrize("symmetric", [True, False])
def test_dense_compress_removes_symmetric_zero_points(symmetric):
    module = nn.Linear(64, 64, bias=False)
    scheme = QuantizationScheme(
        targets=["Linear"],
        input_activations=QuantizationArgs(
            num_bits=8, strategy="tensor", symmetric=symmetric
        ),
    )
    initialize_module_for_quantization(module, scheme)
    assert hasattr(module, "input_zero_point")

    compress_module(module)

    assert module.quantization_scheme.format == CompressionFormat.dense
    state_dict = get_direct_state_dict(module)
    assert "input_scale" in state_dict
    assert ("input_zero_point" in state_dict) is not symmetric


@pytest.mark.parametrize("symmetric", [True, False])
def test_dense_compress_removes_symmetric_attention_zero_points(symmetric):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
    )
    model = LlamaForCausalLM(config)
    apply_quantization_config(
        model,
        QuantizationConfig(
            config_groups={
                "attention": QuantizationScheme(
                    targets=["LlamaAttention"],
                    input_activations=QuantizationArgs(
                        num_bits=8, strategy="tensor", symmetric=symmetric
                    ),
                )
            }
        ),
    )
    attention = model.model.layers[0].self_attn
    assert hasattr(attention, "q_zero_point")

    ModelCompressor.from_pretrained_model(model).compress_model(model)

    state_dict = get_direct_state_dict(attention)
    for base_name in ("q", "k", "v"):
        assert f"{base_name}_scale" in state_dict
        assert (f"{base_name}_zero_point" in state_dict) is not symmetric


@pytest.mark.parametrize("symmetric", [True, False])
def test_dense_compress_removes_symmetric_weight_zero_points(symmetric):
    module = nn.Linear(64, 64, bias=False)
    scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(num_bits=8, strategy="channel", symmetric=symmetric),
        format=CompressionFormat.dense.value,
    )
    initialize_module_for_quantization(module, scheme)
    assert hasattr(module, "weight_zero_point")

    compress_module(module)

    assert module.quantization_scheme.format == CompressionFormat.dense
    state_dict = get_direct_state_dict(module)
    assert "weight" in state_dict
    assert ("weight_zero_point" in state_dict) is not symmetric
