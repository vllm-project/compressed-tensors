"""Review reproductions for PR 902. Run with PYTHONPATH=src .venv/bin/python -m pytest .pr-review/test_pr_902_review.py -q."""

import json

import pytest
import torch
from compressed_tensors.compressors import (
    FloatQuantizationCompressor,
    MXFP4PackedCompressor,
)
from compressed_tensors.entrypoints.convert import FP8Converter, convert_checkpoint
from compressed_tensors.quantization import QuantizationStrategy
from safetensors.torch import load_file, save_file
from transformers.integrations.finegrained_fp8 import Fp8Dequantize


def write_checkpoint(path, tensors, **config_overrides):
    path.mkdir(exist_ok=True)
    config = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        **config_overrides,
    }
    (path / "config.json").write_text(json.dumps({"quantization_config": config}))
    save_file(tensors, path / "model.safetensors")
    return FP8Converter.from_pretrained(str(path))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float8_e8m0fnu])
def test_mixed_fp8_fp4_power_of_two_scales_preserve_weights(tmp_path, dtype):
    source = tmp_path / "source"
    output = tmp_path / "output"
    fp8_weight = torch.ones(128, 128).to(torch.float8_e4m3fn)
    fp4_weight = torch.full((128, 64), 0x22, dtype=torch.int8)
    fp8_scale = torch.full((1, 1), 2.0).to(dtype)
    fp4_scale = torch.full((128, 4), 2.0).to(dtype)
    converter = write_checkpoint(source, {
        "attention.proj.weight": fp8_weight,
        "attention.proj.weight_scale_inv": fp8_scale,
        "experts.proj.weight": fp4_weight,
        "experts.proj.scale": fp4_scale,
    })
    convert_checkpoint(source, output, converter, device="cpu", max_workers=1)
    converted = load_file(output / "model.safetensors")
    schemes = converter.update_config(None).config_groups
    reference = Fp8Dequantize(None)
    for name, weight, scale, scheme, compressor, param in [
        ("attention.proj", fp8_weight, fp8_scale, schemes["group_0_fp8"], FloatQuantizationCompressor, "weight"),
        ("experts.proj", fp4_weight, fp4_scale, schemes["group_1_fp4"], MXFP4PackedCompressor, "weight_packed"),
    ]:
        actual = compressor.decompress({param: converted[f"{name}.{param}"], "weight_scale": converted[f"{name}.weight_scale"]}, scheme)["weight"]
        expected = reference._dequantize_one(weight, scale, torch.float32)
        torch.testing.assert_close(actual.float(), expected)


def test_generalized_targets_keep_mixed_projection_precisions_separate(tmp_path):
    fp8_name = "model.layers.0.ffn.experts.0.w1"
    fp4_name = "model.layers.0.ffn.experts.0.w2"
    tensors = {
        f"{fp8_name}.weight": torch.ones(128, 128).to(torch.float8_e4m3fn),
        f"{fp8_name}.scale": torch.ones(1, 1),
        f"{fp4_name}.weight": torch.full((128, 64), 0x22, dtype=torch.int8),
        f"{fp4_name}.scale": torch.ones(128, 4),
    }
    converter = write_checkpoint(tmp_path, tensors)
    converted = converter.process(tensors)
    assert f"{fp8_name}.weight" in converted, (converter.fp8_targets, converter.fp4_targets, {k: str(v.dtype) for k, v in converted.items()})


def test_fp8_uint8_exponent_scales_preserve_values(tmp_path):
    weight = torch.ones(128, 128).to(torch.float8_e4m3fn)
    scale = torch.full((1, 1), 127, dtype=torch.uint8)
    tensors = {"proj.weight": weight, "proj.scale": scale}
    converter = write_checkpoint(tmp_path, tensors, scale_fmt="ue8m0")
    converted = converter.process(tensors)
    scheme = converter.update_config(None).config_groups["group_0_fp8"]
    actual = FloatQuantizationCompressor.decompress({"weight": converted["proj.weight"], "weight_scale": converted["proj.weight_scale"]}, scheme)["weight"]
    expected = Fp8Dequantize(None)._dequantize_one(weight, scale, torch.float32)
    torch.testing.assert_close(actual.float(), expected)


def test_fp4_float_scales_preserve_values(tmp_path):
    weight = torch.full((128, 64), 0x22, dtype=torch.int8)
    scale = torch.full((128, 4), 1.5)
    tensors = {"proj.weight": weight, "proj.scale": scale}
    converter = write_checkpoint(tmp_path, tensors, expert_dtype="fp4", scale_fmt="float")
    converted = converter.process(tensors)
    scheme = converter.update_config(None).config_groups["group_1_fp4"]
    actual = MXFP4PackedCompressor.decompress({"weight_packed": converted["proj.weight_packed"], "weight_scale": converted["proj.weight_scale"]}, scheme)["weight"]
    expected = Fp8Dequantize(None)._dequantize_one(weight, scale, torch.float32)
    torch.testing.assert_close(actual.float(), expected)


def test_static_activation_quantization_is_preserved(tmp_path):
    tensors = {
        "proj.weight": torch.ones(128, 128).to(torch.float8_e4m3fn),
        "proj.weight_scale_inv": torch.ones(1, 1),
        "proj.activation_scale": torch.tensor(0.25),
    }
    converter = write_checkpoint(tmp_path, tensors, activation_scheme="static")
    scheme = converter.update_config(None).config_groups["group_0_fp8"]
    assert scheme.input_activations.dynamic is False
    assert "proj.input_scale" in converter.process(tensors)


def test_per_tensor_weight_quantization_is_preserved(tmp_path):
    tensors = {
        "proj.weight": torch.ones(256, 256).to(torch.float8_e4m3fn),
        "proj.weight_scale_inv": torch.tensor(2.0),
    }
    converter = write_checkpoint(tmp_path, tensors, weight_block_size=None)
    scheme = converter.update_config(None).config_groups["group_0_fp8"]
    assert scheme.weights.strategy == QuantizationStrategy.TENSOR


def test_validate_rejects_untargeted_scales():
    converter = FP8Converter(fp8_targets=["targeted"])
    with pytest.raises(ValueError):
        converter.validate({"orphan.weight_scale_inv": torch.empty(1, 1, device="meta")})
