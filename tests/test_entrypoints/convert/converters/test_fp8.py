# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import torch
from compressed_tensors.entrypoints.convert import FP8Converter
from compressed_tensors.entrypoints.convert.converters.fp8_helpers import (
    encode_fp4_scale,
    encode_fp8_scale,
)
from compressed_tensors.quantization import QuantizationStrategy
from compressed_tensors.utils.match import match_name
from safetensors.torch import save_file


def _write_checkpoint(path, config: dict, tensors: dict):
    """Write a local checkpoint with a config file and a safetensors shard."""
    with open(path / "config.json", "w") as f:
        json.dump(config, f)
    save_file(tensors, str(path / "model.safetensors"))


def _fp8_checkpoint_tensors() -> dict:
    return {
        "model.layers.0.mlp.up_proj.weight": torch.zeros(
            256, 256, dtype=torch.float8_e4m3fn
        ),
        "model.layers.0.mlp.up_proj.weight_scale_inv": torch.ones(
            2, 2, dtype=torch.float32
        ),
        "model.layers.0.ffn.experts.0.w1.weight": torch.zeros(
            256, 256, dtype=torch.int8
        ),
        "model.layers.0.ffn.experts.0.w1.scale": torch.ones(8, 8, dtype=torch.float32),
        "model.embed_tokens.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
    }


@pytest.fixture
def fp8_config() -> dict:
    # model_type deliberately not registered in transformers: from_pretrained
    # reads config.json directly and must not depend on AutoConfig
    return {
        "architectures": ["TotallyUnknownForCausalLM"],
        "model_type": "totally_unknown",
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [64, 64],
        },
    }


@pytest.mark.unit
def test_fp8_converter_from_pretrained_reads_config_json(tmp_path, fp8_config):
    _write_checkpoint(tmp_path, fp8_config, _fp8_checkpoint_tensors())

    converter = FP8Converter.from_pretrained(str(tmp_path))

    assert converter.weight_block_size == (64, 64)
    assert converter.ignore == ["lm_head"]
    # both fp8 and fp4 targets are detected from the safetensors headers
    assert any("up_proj" in target for target in converter.fp8_targets)
    assert any("experts" in target for target in converter.fp4_targets)

    config = converter.update_config(None)
    formats = {group.format for group in config.config_groups.values()}
    assert len(formats) == 2  # mixed fp8 + fp4 checkpoint


@pytest.mark.unit
def test_fp8_converter_from_pretrained_cascades_to_text_config(tmp_path, fp8_config):
    # quantization_config nested under text_config, as in composite checkpoints
    config = dict(fp8_config)
    config.pop("quantization_config")
    config["text_config"] = {
        "quantization_config": {
            "quant_method": "fp8",
            "modules_to_not_convert": ["vision_tower"],
        }
    }
    _write_checkpoint(tmp_path, config, _fp8_checkpoint_tensors())

    converter = FP8Converter.from_pretrained(str(tmp_path))

    # no weight_block_size in the config: the block size is inferred from the
    # scale grid ([2, 2] over a [256, 256] weight -> (128, 128)), the same
    # derivation transformers' dequantizer performs
    assert converter.weight_block_size == (128, 128)
    assert r"re:.*vision_tower(\.|$)" in converter.ignore


@pytest.mark.unit
def test_fp8_converter_ignore_stops_at_module_boundary(tmp_path, fp8_config):
    # Qwen3.6-27B-FP8 lists "mlp.gate" for every layer although its mlps are
    # dense, so the entry must not also cover the quantized "mlp.gate_proj"
    prefix = "model.layers.0.mlp"
    fp8_config["quantization_config"]["modules_to_not_convert"] = [
        f"{prefix}.gate",
        "visual",
    ]
    tensors = {
        f"{prefix}.gate_proj.weight": torch.zeros(128, 128, dtype=torch.float8_e4m3fn),
        f"{prefix}.gate_proj.weight_scale_inv": torch.ones(2, 2, dtype=torch.float32),
        f"{prefix}.gate.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
        "model.visual.blocks.0.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
    }
    _write_checkpoint(tmp_path, fp8_config, tensors)

    converter = FP8Converter.from_pretrained(str(tmp_path))

    converted = converter.validate(dict(tensors))
    assert f"{prefix}.gate_proj.weight_scale" in converted
    assert f"{prefix}.gate_proj.weight_scale_inv" not in converted

    ignore = converter.update_config(None).ignore
    for name, ignored in {
        f"{prefix}.gate_proj": False,
        f"{prefix}.gate": True,
        "model.visual.blocks.0": True,
    }.items():
        assert any(match_name(name, pattern) for pattern in ignore) == ignored


@pytest.mark.unit
def test_fp8_converter_from_pretrained_requires_quant_config(tmp_path, fp8_config):
    config = dict(fp8_config)
    config.pop("quantization_config")
    _write_checkpoint(tmp_path, config, _fp8_checkpoint_tensors())

    with pytest.raises(ValueError, match="does not contain quantization_config"):
        FP8Converter.from_pretrained(str(tmp_path))


@pytest.mark.unit
def test_fp8_converter_from_pretrained_rejects_non_fp8_config(tmp_path, fp8_config):
    fp8_config["quantization_config"] = {"quant_method": "awq"}
    _write_checkpoint(tmp_path, fp8_config, _fp8_checkpoint_tensors())

    with pytest.raises(ValueError, match="not an fp8 config"):
        FP8Converter.from_pretrained(str(tmp_path))


def _fp8_only_checkpoint_tensors(scale_shape) -> dict:
    return {
        "model.layers.0.mlp.up_proj.weight": torch.zeros(
            256, 256, dtype=torch.float8_e4m3fn
        ),
        "model.layers.0.mlp.up_proj.weight_scale_inv": torch.ones(
            scale_shape, dtype=torch.float32
        ),
        "model.embed_tokens.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
    }


@pytest.mark.unit
def test_fp8_converter_infers_block_size_from_scale_shape(tmp_path, fp8_config):
    # the config omits weight_block_size; a 2d scale grid ([4, 4] over a
    # [256, 256] weight) pins the block size, derived from the scale shape the
    # same way transformers' dequantizer does
    config = dict(fp8_config)
    config["quantization_config"] = {"quant_method": "fp8"}
    _write_checkpoint(
        tmp_path, config, _fp8_only_checkpoint_tensors(scale_shape=(4, 4))
    )

    converter = FP8Converter.from_pretrained(str(tmp_path))
    assert converter.weight_block_size == (64, 64)


@pytest.mark.unit
def test_fp8_converter_per_tensor_when_block_size_omitted(tmp_path, fp8_config):
    # transformers and vllm assume per-tensor quantization when weight_block_size
    # is omitted; single-element scales confirm it
    config = dict(fp8_config)
    config["quantization_config"] = {"quant_method": "fp8"}
    _write_checkpoint(tmp_path, config, _fp8_only_checkpoint_tensors(scale_shape=(1,)))

    converter = FP8Converter.from_pretrained(str(tmp_path))
    assert converter.weight_block_size is None

    quant_config = converter.update_config(None)
    (group,) = quant_config.config_groups.values()
    assert group.weights.strategy == QuantizationStrategy.TENSOR
    assert group.input_activations.strategy == QuantizationStrategy.TENSOR
    assert group.weights.block_structure is None


@pytest.mark.unit
def test_fp8_converter_unresolvable_block_size_raises(tmp_path, fp8_config):
    # a grid that does not evenly tile the weight (deepseek's 576-row
    # kv_a_proj_with_mqa under a 128-row block produces a ceil-divided [5, 56]
    # grid) resolves to no single block size from the shapes alone
    config = dict(fp8_config)
    config["quantization_config"] = {"quant_method": "fp8"}
    tensors = {
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": torch.zeros(
            576, 7168, dtype=torch.float8_e4m3fn
        ),
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale_inv": torch.ones(
            5, 56, dtype=torch.float32
        ),
    }
    _write_checkpoint(tmp_path, config, tensors)

    with pytest.raises(ValueError, match="weight_block_size"):
        FP8Converter.from_pretrained(str(tmp_path))


@pytest.mark.unit
def test_fp8_converter_mixed_granularity_raises(tmp_path, fp8_config):
    # fp8 modules mixing per-tensor and block scales cannot be described by a
    # single scheme when the config does not pin the block size
    config = dict(fp8_config)
    config["quantization_config"] = {"quant_method": "fp8"}
    tensors = {
        "model.layers.0.mlp.up_proj.weight": torch.zeros(
            256, 256, dtype=torch.float8_e4m3fn
        ),
        "model.layers.0.mlp.up_proj.weight_scale_inv": torch.ones(
            2, 2, dtype=torch.float32
        ),
        "model.layers.0.self_attn.q_proj.weight": torch.zeros(
            256, 256, dtype=torch.float8_e4m3fn
        ),
        "model.layers.0.self_attn.q_proj.weight_scale_inv": torch.ones(
            1, dtype=torch.float32
        ),
    }
    _write_checkpoint(tmp_path, config, tensors)

    with pytest.raises(ValueError, match="mixed scale granularities"):
        FP8Converter.from_pretrained(str(tmp_path))


@pytest.mark.unit
def test_encode_fp8_scale_decodes_uint8_e8m0():
    # mxfp8 checkpoints ship e8m0 exponents as raw uint8 bytes: the scale is
    # 2 ** (byte - 127), not the byte value itself
    scale = torch.tensor([0, 127, 128, 255], dtype=torch.uint8)

    out = encode_fp8_scale(scale)

    assert out.dtype == torch.float32
    torch.testing.assert_close(
        out, torch.tensor([2.0**-127, 1.0, 2.0, 2.0**128], dtype=torch.float32)
    )


@pytest.mark.unit
def test_encode_fp4_scale_rounds_to_nearest_power_of_two():
    scale = torch.tensor([3.0, 0.9, 6.0, 2.0**-200, 0.0], dtype=torch.float32)

    out = encode_fp4_scale(scale)

    assert out.dtype == torch.uint8
    # 3.0 -> 4 (byte 129); 0.9 -> 1 (byte 127; flooring would give 0.5, nearly
    # a 2x error); 6.0 -> 8 (byte 130); tiny/zero scales saturate at the
    # smallest positive fp32 normal 2**-126 (byte 1)
    assert out.tolist() == [129, 127, 130, 1, 1]


@pytest.mark.skipif(
    not hasattr(torch, "float8_e8m0fnu"), reason="torch lacks float8_e8m0fnu"
)
@pytest.mark.unit
def test_encode_scales_from_e8m0_dtype():
    # the float8_e8m0fnu bit pattern already holds the biased exponent byte
    # (0xff is nan in the e8m0 dtype, so 0xfe is the largest exponent tested)
    scale = torch.tensor([0, 127, 128, 254], dtype=torch.uint8).view(
        torch.float8_e8m0fnu
    )

    torch.testing.assert_close(
        encode_fp8_scale(scale),
        torch.tensor([2.0**-127, 1.0, 2.0, 2.0**127], dtype=torch.float32),
    )
    assert encode_fp4_scale(scale).tolist() == [0, 127, 128, 254]
