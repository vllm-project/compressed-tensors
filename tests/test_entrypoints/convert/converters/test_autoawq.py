# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import torch
from compressed_tensors.compressors.pack_quantized import PackedQuantizationCompressor
from compressed_tensors.config import CompressionFormat
from compressed_tensors.entrypoints.convert import AutoAWQConverter, convert_checkpoint
from compressed_tensors.quantization import (
    QuantizationConfig,
    QuantizationStatus,
    QuantizationStrategy,
)
from safetensors.torch import load_file, save_file
from transformers import AutoConfig


def _pack_int4(values: torch.Tensor) -> torch.Tensor:
    values = values.to(torch.int32)
    packed = torch.zeros(values.shape[0], values.shape[1] // 8, dtype=torch.int32)
    for offset in range(8):
        packed |= values[:, offset::8] << (offset * 4)
    return packed


@pytest.mark.unit
def test_unpack_awq_and_reverse_order():
    packed_values = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int8)
    qweight = _pack_int4(packed_values)

    unpacked, _ = AutoAWQConverter.unpack_awq(qweight, None, bits=4)
    reordered, _ = AutoAWQConverter.reverse_awq_order(unpacked, None, bits=4)

    assert torch.equal(torch.bitwise_and(unpacked, 15), packed_values)
    assert torch.equal(
        torch.bitwise_and(reordered, 15),
        torch.tensor([[0, 4, 1, 5, 2, 6, 3, 7]], dtype=torch.int8),
    )


@pytest.mark.unit
@pytest.mark.parametrize("zero_point", [True, False])
def test_autoawq_converter_processes_gemm_tensors(zero_point):
    converter = AutoAWQConverter(
        group_size=2,
        targets=[r"re:.*proj$"],
        zero_point=zero_point,
    )
    qweight_values = torch.tensor(
        [
            [8, 9, 10, 11, 12, 13, 14, 15],
            [0, 1, 2, 3, 4, 5, 6, 7],
        ],
        dtype=torch.int8,
    )
    qzeros_values = torch.tensor([[8, 8, 8, 8, 8, 8, 8, 8]], dtype=torch.int8)
    scales = torch.ones(1, 8, dtype=torch.float16)
    tensors = {
        "model.layers.0.mlp.up_proj.qweight": _pack_int4(qweight_values),
        "model.layers.0.mlp.up_proj.qzeros": _pack_int4(qzeros_values),
        "model.layers.0.mlp.up_proj.scales": scales,
        "model.embed_tokens.weight": torch.ones(4, 4),
    }
    if not zero_point:
        del tensors["model.layers.0.mlp.up_proj.qzeros"]

    # Validate returns meta tensor dict
    result = converter.validate(tensors)

    assert "model.layers.0.mlp.up_proj.qweight" not in result
    assert "model.layers.0.mlp.up_proj.qzeros" not in result
    assert "model.layers.0.mlp.up_proj.scales" not in result
    assert "model.layers.0.mlp.up_proj.weight_packed" in result
    assert "model.layers.0.mlp.up_proj.weight_shape" in result
    assert "model.layers.0.mlp.up_proj.weight_scale" in result
    assert result["model.layers.0.mlp.up_proj.weight_packed"].dtype == torch.int32
    assert result["model.layers.0.mlp.up_proj.weight_shape"].dtype == torch.int64
    assert result["model.layers.0.mlp.up_proj.weight_scale"].dtype == torch.float16

    if zero_point:
        assert "model.layers.0.mlp.up_proj.weight_zero_point" in result
        assert (
            result["model.layers.0.mlp.up_proj.weight_zero_point"].dtype == torch.int32
        )
    else:
        assert "model.layers.0.mlp.up_proj.weight_zero_point" not in result

    assert "model.embed_tokens.weight" in result

    # Process converts actual tensors
    converter.process(tensors)

    assert "model.layers.0.mlp.up_proj.qweight" not in tensors
    assert "model.layers.0.mlp.up_proj.qzeros" not in tensors
    assert "model.layers.0.mlp.up_proj.scales" not in tensors
    assert "model.layers.0.mlp.up_proj.weight" not in tensors
    assert tensors["model.layers.0.mlp.up_proj.weight_packed"].shape == (8, 1)
    assert torch.equal(
        tensors["model.layers.0.mlp.up_proj.weight_shape"], torch.tensor([8, 2])
    )
    assert tensors["model.layers.0.mlp.up_proj.weight_scale"].shape == (8, 1)
    assert tensors["model.layers.0.mlp.up_proj.weight_scale"].is_contiguous()

    if zero_point:
        assert tensors["model.layers.0.mlp.up_proj.weight_zero_point"].shape == (1, 1)
    else:
        assert "model.layers.0.mlp.up_proj.weight_zero_point" not in tensors


@pytest.mark.unit
def test_autoawq_converter_config_from_autoawq_config():
    converter = AutoAWQConverter.from_autoawq_config(
        {
            "bits": 4,
            "group_size": 64,
            "zero_point": True,
            "version": "gemm",
            "modules_to_not_convert": ["vision_tower"],
        },
    )

    config = converter.update_config(None)
    scheme = config.config_groups["config_group_0"]

    assert config.format == CompressionFormat.pack_quantized.value
    assert config.quantization_status == QuantizationStatus.COMPRESSED
    assert config.ignore == ["lm_head", "re:.*vision_tower.*"]
    assert scheme.format == CompressionFormat.pack_quantized.value
    assert scheme.weights.num_bits == 4
    assert scheme.weights.strategy == QuantizationStrategy.GROUP
    assert scheme.weights.group_size == 64
    assert scheme.weights.symmetric is False


@pytest.mark.unit
@pytest.mark.parametrize(
    ("group_size", "strategy"),
    [
        pytest.param(-1, QuantizationStrategy.CHANNEL, id="channelwise"),
        pytest.param(32, QuantizationStrategy.GROUP, id="grouped"),
    ],
)
def test_autoawq_converter_packed_checkpoint(tmp_path, group_size, strategy):
    in_features = 64
    out_features = 64
    group_width = in_features if group_size == -1 else group_size
    groups = in_features // group_width
    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "destination"
    (source / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "quantization_config": {
                    "quant_method": "awq",
                    "group_size": group_size,
                    "zero_point": True,
                    "version": "gemm",
                },
            }
        ),
        encoding="utf-8",
    )
    prefix = "model.layers.0.mlp.up_proj."
    generator = torch.Generator().manual_seed(0)
    weight = torch.randint(
        16, (in_features, out_features), dtype=torch.int8, generator=generator
    )
    zero_point = torch.randint(
        16, (groups, out_features), dtype=torch.int8, generator=generator
    )
    scale = torch.arange(1, groups * out_features + 1, dtype=torch.float16)
    scale = scale.reshape(groups, out_features) / scale.numel()

    def pack_gemm(values):
        # GEMM packs eight output channels in this order within each int32 word.
        ordered = values.reshape(-1, 8)[:, [0, 2, 4, 6, 1, 3, 5, 7]]
        return _pack_int4(ordered.reshape_as(values))

    save_file(
        {
            prefix + "qweight": pack_gemm(weight),
            prefix + "qzeros": pack_gemm(zero_point),
            prefix + "scales": scale,
        },
        source / "model.safetensors",
    )

    converter = AutoAWQConverter.from_pretrained(str(source))
    convert_checkpoint(source, destination, converter, max_workers=1, device="cpu")

    config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
    quant_config = QuantizationConfig.model_validate(config["quantization_config"])
    scheme = quant_config.config_groups["config_group_0"]
    assert scheme.weights.strategy == strategy
    assert scheme.weights.group_size == group_size
    tensors = load_file(destination / "model.safetensors")
    module_tensors = {
        name.removeprefix(prefix): value for name, value in tensors.items()
    }
    dequantized = PackedQuantizationCompressor.decompress(module_tensors, scheme)
    group_index = torch.arange(in_features) // group_width
    expected = (weight - zero_point[group_index]) * scale[group_index]
    torch.testing.assert_close(dequantized["weight"], expected.T, rtol=0, atol=0)


@pytest.mark.unit
def test_autoawq_converter_from_pretrained(monkeypatch):
    class MockConfig:
        quantization_config = {
            "quant_method": "awq",
            "bits": 4,
            "group_size": 32,
            "zero_point": True,
            "version": "gemm",
            "modules_to_not_convert": ["visual"],
        }

    def mock_from_pretrained(model_name_or_path, trust_remote_code=False):
        assert model_name_or_path == "test/model"
        assert trust_remote_code is True
        return MockConfig()

    monkeypatch.setattr(AutoConfig, "from_pretrained", mock_from_pretrained)

    converter = AutoAWQConverter.from_pretrained(
        "test/model",
        trust_remote_code=True,
    )

    assert converter.bits == 4
    assert converter.group_size == 32
    assert converter.zero_point is True
    assert converter.version == "gemm"
    assert converter.ignore == ["lm_head", "re:.*visual.*"]


@pytest.mark.unit
def test_autoawq_converter_dependencies():
    converter = AutoAWQConverter(targets=[r"re:.*down_proj$"])

    assert converter.get_dependencies("model.layers.0.mlp.down_proj.qweight") == {
        "model.layers.0.mlp.down_proj.qzeros",
        "model.layers.0.mlp.down_proj.scales",
    }
    assert converter.get_dependencies("model.layers.0.mlp.up_proj.qweight") == set()

    symmetric_converter = AutoAWQConverter(
        targets=[r"re:.*down_proj$"],
        zero_point=False,
    )
    assert symmetric_converter.get_dependencies(
        "model.layers.0.mlp.down_proj.qweight"
    ) == {"model.layers.0.mlp.down_proj.scales"}


@pytest.mark.unit
def test_autoawq_converter_validate_requires_dependencies():
    converter = AutoAWQConverter()

    with pytest.raises(ValueError, match="without corresponding"):
        converter.validate(
            {"model.layers.0.mlp.down_proj.qweight": torch.zeros(1, 1, device="meta")}
        )


@pytest.mark.unit
@pytest.mark.parametrize("zero_point", [True, False])
def test_autoawq_converter_validate_returns_correct_meta_tensors(zero_point):
    converter = AutoAWQConverter(
        group_size=2,
        targets=[r"re:.*proj$"],
        zero_point=zero_point,
    )
    tensors = {
        "model.layers.0.mlp.up_proj.qweight": torch.empty(
            2, 1, dtype=torch.int32, device="meta"
        ),
        "model.layers.0.mlp.up_proj.scales": torch.empty(
            1, 8, dtype=torch.float16, device="meta"
        ),
        "model.embed_tokens.weight": torch.empty(
            4, 4, dtype=torch.bfloat16, device="meta"
        ),
    }
    if zero_point:
        tensors["model.layers.0.mlp.up_proj.qzeros"] = torch.empty(
            1, 1, dtype=torch.int32, device="meta"
        )

    result = converter.validate(tensors)

    assert "model.layers.0.mlp.up_proj.qweight" not in result
    assert "model.layers.0.mlp.up_proj.qzeros" not in result
    assert "model.layers.0.mlp.up_proj.scales" not in result
    assert result["model.layers.0.mlp.up_proj.weight_packed"].dtype == torch.int32
    assert result["model.layers.0.mlp.up_proj.weight_shape"].dtype == torch.int64
    assert result["model.layers.0.mlp.up_proj.weight_scale"].dtype == torch.float16

    if zero_point:
        assert (
            result["model.layers.0.mlp.up_proj.weight_zero_point"].dtype == torch.int32
        )
    else:
        assert "model.layers.0.mlp.up_proj.weight_zero_point" not in result

    assert "model.embed_tokens.weight" in result


@pytest.mark.unit
@pytest.mark.parametrize("scale_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_autoawq_converter_validate_weight_scale_dtype(scale_dtype):
    converter = AutoAWQConverter(
        group_size=2,
        targets=[r"re:.*proj$"],
        zero_point=False,
    )
    tensors = {
        "model.layers.0.mlp.up_proj.qweight": torch.empty(
            2, 1, dtype=torch.int32, device="meta"
        ),
        "model.layers.0.mlp.up_proj.scales": torch.empty(
            1, 8, dtype=scale_dtype, device="meta"
        ),
        "model.embed_tokens.weight": torch.empty(
            4, 4, dtype=torch.bfloat16, device="meta"
        ),
    }

    result = converter.validate(tensors)

    assert result["model.layers.0.mlp.up_proj.weight_scale"].dtype == scale_dtype


@pytest.mark.unit
def test_autoawq_converter_update_config_merges():
    converter = AutoAWQConverter(group_size=128, targets=["Linear"])

    config = converter.update_config(None)
    assert config is not None
    assert len(config.config_groups) == 1
    assert "config_group_0" in config.config_groups

    converter2 = AutoAWQConverter(group_size=64, targets=["Linear"])
    merged = converter2.update_config(config)
    assert merged is config
    assert len(merged.config_groups) == 2
