# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import re

import pytest
import torch
from compressed_tensors.entrypoints.convert import (
    Converter,
    MoEExpertLinearizer,
    MoEExpertPacker,
    convert_checkpoint,
)
from compressed_tensors.utils.safetensors_load import (
    get_checkpoint_files,
    get_weight_map,
)
from safetensors import safe_open
from safetensors.torch import save_file


NUM_EXPERTS = 4
OUT = 6
IN = 8
PROJS = ("gate_up_proj", "down_proj")
# per-projection param shapes of the packed tensors; the expert dim is
# prepended, mirroring MoEExpertPacker's output for the NVFP4 params below
PACKED_PARAM_SHAPES = {
    "gate_up_proj": {
        "weight_packed": (2 * OUT, IN // 4),
        "weight_scale": (2 * OUT, IN // 4),
        "weight_global_scale": (2,),
        "input_global_scale": (2,),
    },
    "down_proj": {
        "weight_packed": (OUT, IN // 4),
        "weight_scale": (OUT, IN // 4),
        "weight_global_scale": (1,),
        "input_global_scale": (1,),
    },
}

# 3D packed tiny MoE from the inference-optimization tiny-models collection:
# experts are stacked as e.g. mlp.experts.gate_up_proj [8, 512, 256]
TINY_PACKED_MODEL_ID = "inference-optimization/Qwen3.8-Flash-Next-0.2B-A0.2B"
TINY_MODEL_NUM_EXPERTS = 8


def _packed_name(layer, proj, param):
    return f"model.layers.{layer}.mlp.experts.{proj}.{param}"


def _expert_name(layer, expert, proj, param):
    return f"model.layers.{layer}.mlp.experts.{expert}.{proj}.{param}"


def _packed_value(expert, proj, half=None):
    """Distinct fill values so split ordering and halves are checkable."""
    if proj == "gate_up_proj":
        return float(expert + 1) if half == 0 else float(100 + expert + 1)
    return float(expert + 1)


@pytest.fixture
def mock_3d_moe_checkpoint(tmp_path):
    """Mock 3D (packed) NVFP4 MoE checkpoint: one stacked tensor per projection."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    tensors = {}
    for layer in (0, 1):
        for proj in PROJS:
            for param, shape in PACKED_PARAM_SHAPES[proj].items():
                dtype = torch.uint8 if param == "weight_packed" else torch.float32
                if proj == "gate_up_proj":
                    # gate and up halves concatenated along dim 1, exactly as
                    # MoEExpertPacker(fuse_gate_up=True) would stack them
                    halves = [
                        torch.stack(
                            [
                                torch.full(
                                    (shape[0] // 2, *shape[1:]),
                                    _packed_value(e, proj, half),
                                )
                                for e in range(NUM_EXPERTS)
                            ]
                        )
                        for half in (0, 1)
                    ]
                    packed = torch.cat(halves, dim=1).to(dtype)
                else:
                    packed = torch.stack(
                        [
                            torch.full(shape, _packed_value(e, proj))
                            for e in range(NUM_EXPERTS)
                        ]
                    ).to(dtype)
                tensors[_packed_name(layer, proj, param)] = packed
        tensors[f"model.layers.{layer}.mlp.gate.weight"] = torch.randn(NUM_EXPERTS, IN)
    tensors["model.embed_tokens.weight"] = torch.randn(10, IN)

    save_file(tensors, str(checkpoint / "model.safetensors"))
    with open(checkpoint / "config.json", "w") as f:
        json.dump({"num_experts": NUM_EXPERTS, "model_type": "test"}, f)
    return checkpoint


def _load(path):
    with safe_open(str(path / "model.safetensors"), framework="pt") as f:
        return {name: f.get_tensor(name) for name in f.keys()}


@pytest.mark.unit
def test_from_pretrained_plan(mock_3d_moe_checkpoint):
    conv = MoEExpertLinearizer.from_pretrained(str(mock_3d_moe_checkpoint))

    # 2 layers * 2 projections * 4 params
    assert conv.packed_names == sorted(
        _packed_name(layer, proj, param)
        for layer in (0, 1)
        for proj in PROJS
        for param in PACKED_PARAM_SHAPES[proj]
    )
    assert conv.num_experts == NUM_EXPERTS
    assert conv.split_gate_up

    split = conv._by_source[_packed_name(0, "down_proj", "weight_packed")]
    assert split.module == "model.layers.0.mlp.experts"
    assert not split.fused_gate_up
    assert split.outputs == [
        _expert_name(0, e, "down_proj", "weight_packed") for e in range(NUM_EXPERTS)
    ]

    fused = conv._by_source[_packed_name(0, "gate_up_proj", "weight_packed")]
    assert fused.fused_gate_up
    assert fused.outputs == [
        out
        for e in range(NUM_EXPERTS)
        for out in (
            _expert_name(0, e, "gate_proj", "weight_packed"),
            _expert_name(0, e, "up_proj", "weight_packed"),
        )
    ]


@pytest.mark.unit
def test_from_pretrained_no_match_raises(mock_3d_moe_checkpoint):
    with pytest.raises(ValueError, match="No tensors matched"):
        MoEExpertLinearizer.from_pretrained(
            str(mock_3d_moe_checkpoint), expert_pattern=r"\.nonexistent\."
        )


@pytest.mark.unit
def test_already_linearized_raises(tmp_path):
    # a 2D per-expert tensor that still matches the packed expert pattern
    tensors = {
        "model.layers.0.mlp.experts.0.gate_proj.weight_packed": torch.zeros(
            OUT, IN // 4, dtype=torch.uint8
        )
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with open(tmp_path / "config.json", "w") as f:
        json.dump({"num_experts": NUM_EXPERTS, "model_type": "test"}, f)

    with pytest.raises(ValueError, match="already"):
        MoEExpertLinearizer.from_pretrained(str(tmp_path))


@pytest.mark.unit
def test_from_pretrained_disagreeing_expert_counts_raises(tmp_path):
    # both tensors match the pattern but disagree on dim 0
    tensors = {
        "model.layers.0.mlp.experts.down_proj": torch.zeros(NUM_EXPERTS, OUT, IN // 4),
        "model.layers.1.mlp.experts.down_proj": torch.zeros(
            NUM_EXPERTS - 1, OUT, IN // 4
        ),
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with open(tmp_path / "config.json", "w") as f:
        json.dump({"num_experts": NUM_EXPERTS, "model_type": "test"}, f)

    with pytest.raises(ValueError, match="disagree on the expert count"):
        MoEExpertLinearizer.from_pretrained(str(tmp_path))


@pytest.mark.unit
def test_from_pretrained_odd_gate_up_dim_raises(tmp_path):
    # gate_up weight with an odd (unsplittable) output-feature dim
    tensors = {
        "model.layers.0.mlp.experts.gate_up_proj.weight_packed": torch.zeros(
            NUM_EXPERTS, 2 * OUT + 1, IN // 4, dtype=torch.uint8
        )
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with open(tmp_path / "config.json", "w") as f:
        json.dump({"num_experts": NUM_EXPERTS, "model_type": "test"}, f)

    with pytest.raises(ValueError, match="split_gate_up=False"):
        MoEExpertLinearizer.from_pretrained(str(tmp_path))


@pytest.mark.unit
def test_process_splits_experts_in_order(mock_3d_moe_checkpoint):
    conv = MoEExpertLinearizer.from_pretrained(str(mock_3d_moe_checkpoint))
    result = conv.process(_load(mock_3d_moe_checkpoint))

    # plain stack: one 2D tensor per expert, stacked order preserved
    out = result[_expert_name(0, 2, "down_proj", "weight_packed")]
    assert out.shape == (OUT, IN // 4)
    assert torch.all(out == _packed_value(2, "down_proj"))

    # fused gate_up: gate and up halves split along the output-feature dim
    gate = result[_expert_name(0, 3, "gate_proj", "weight_packed")]
    up = result[_expert_name(0, 3, "up_proj", "weight_packed")]
    assert gate.shape == up.shape == (OUT, IN // 4)
    assert torch.all(gate == _packed_value(3, "gate_up_proj", half=0))
    assert torch.all(up == _packed_value(3, "gate_up_proj", half=1))

    # per-expert scalar qparams unfuse to the gate and up halves of [E, 2]
    assert result[_expert_name(0, 3, "gate_proj", "weight_global_scale")].shape == (1,)
    assert result[_expert_name(0, 3, "up_proj", "weight_global_scale")].shape == (1,)
    assert result[_expert_name(0, 3, "down_proj", "weight_global_scale")].shape == (1,)

    # sources are consumed; non-expert tensors pass through untouched
    assert _packed_name(0, "down_proj", "weight_packed") not in result
    assert _packed_name(0, "gate_up_proj", "weight_packed") not in result
    assert "model.embed_tokens.weight" in result
    assert "model.layers.0.mlp.gate.weight" in result


@pytest.mark.unit
def test_no_split_keeps_gate_up_fused(mock_3d_moe_checkpoint):
    conv = MoEExpertLinearizer.from_pretrained(
        str(mock_3d_moe_checkpoint), split_gate_up=False
    )
    result = conv.process(_load(mock_3d_moe_checkpoint))

    # the fused projection is only split over experts, keeping both halves
    out = result[_expert_name(0, 1, "gate_up_proj", "weight_packed")]
    assert out.shape == (2 * OUT, IN // 4)
    assert torch.all(out[:OUT] == _packed_value(1, "gate_up_proj", half=0))
    assert torch.all(out[OUT:] == _packed_value(1, "gate_up_proj", half=1))
    assert _expert_name(0, 1, "gate_proj", "weight_packed") not in result

    # unfused projections are unchanged by split_gate_up
    assert result[_expert_name(0, 1, "down_proj", "weight_packed")].shape == (
        OUT,
        IN // 4,
    )


@pytest.mark.unit
def test_get_dependencies_is_empty(mock_3d_moe_checkpoint):
    conv = MoEExpertLinearizer.from_pretrained(str(mock_3d_moe_checkpoint))

    # each packed tensor splits independently, so nothing declares partners
    assert conv.get_dependencies(_packed_name(0, "down_proj", "weight_packed")) == set()
    assert conv.get_dependencies("model.embed_tokens.weight") == set()


@pytest.mark.unit
def test_validate_is_meta_safe(mock_3d_moe_checkpoint):
    conv = MoEExpertLinearizer.from_pretrained(str(mock_3d_moe_checkpoint))
    meta = {
        name: torch.empty(t.shape, dtype=t.dtype, device="meta")
        for name, t in _load(mock_3d_moe_checkpoint).items()
    }

    result = conv.validate(meta)

    assert result[_expert_name(0, 0, "gate_proj", "weight_packed")].shape == (
        OUT,
        IN // 4,
    )
    assert all(t.device.type == "meta" for t in result.values())


@pytest.mark.unit
def test_update_config_expands_packed_entries(mock_3d_moe_checkpoint):
    from compressed_tensors.config import CompressionFormat
    from compressed_tensors.quantization import QuantizationConfig, QuantizationScheme
    from compressed_tensors.quantization.quant_scheme import NVFP4

    conv = MoEExpertLinearizer.from_pretrained(str(mock_3d_moe_checkpoint))

    assert conv.update_config(None) is None

    config = QuantizationConfig(
        config_groups={
            "group_0": QuantizationScheme(
                **NVFP4,
                targets=[
                    "Linear",
                    "model.layers.0.mlp.experts.gate_up_proj",
                    "model.layers.1.mlp.experts.down_proj",
                    "re:.*mlp\\.experts\\.gate_up_proj",
                ],
                format=CompressionFormat.nvfp4_pack_quantized.value,
            )
        },
        ignore=["lm_head", "model.layers.0.mlp.experts"],
    )

    out = conv.update_config(config)

    assert out is config  # mutated + returned

    # a packed module expands to every per-expert projection module
    expected_ignore = ["lm_head"]
    for e in range(NUM_EXPERTS):
        expected_ignore += [
            f"model.layers.0.mlp.experts.{e}.down_proj",
            f"model.layers.0.mlp.experts.{e}.gate_proj",
            f"model.layers.0.mlp.experts.{e}.up_proj",
        ]
    assert out.ignore == expected_ignore

    # a packed projection has each expert index inserted (gate/up split);
    # regex entries are left untouched
    assert out.config_groups["group_0"].targets == [
        "Linear",
        *[
            f"model.layers.0.mlp.experts.{e}.{proj}"
            for e in range(NUM_EXPERTS)
            for proj in ("gate_proj", "up_proj")
        ],
        *[f"model.layers.1.mlp.experts.{e}.down_proj" for e in range(NUM_EXPERTS)],
        "re:.*mlp\\.experts\\.gate_up_proj",
    ]


@pytest.mark.unit
def test_update_config_roundtrips_through_packer(mock_3d_moe_checkpoint):
    """update_config of the linearizer is inverted by the packer's."""
    from compressed_tensors.config import CompressionFormat
    from compressed_tensors.quantization import QuantizationConfig, QuantizationScheme
    from compressed_tensors.quantization.quant_scheme import NVFP4

    conv = MoEExpertLinearizer.from_pretrained(str(mock_3d_moe_checkpoint))
    # packer over the linearized names this converter produces
    groups = {}
    for split in conv.splits:
        for out in split.outputs:
            stacked = re.sub(r"\.experts\.\d+\.", ".experts.", out, count=1)
            groups.setdefault(stacked, [])
            if out not in groups[stacked]:
                groups[stacked].append(out)
    for members in groups.values():
        members.sort(
            key=lambda name: int(re.search(r"\.experts\.(\d+)\.", name).group(1))
        )
    packer = MoEExpertPacker(
        expert_pattern=r"\.experts\.\d+\.", groups=groups, fuse_gate_up=True
    )

    packed_config = QuantizationConfig(
        config_groups={
            "group_0": QuantizationScheme(
                **NVFP4,
                targets=[
                    "Linear",
                    "model.layers.0.mlp.experts.gate_up_proj",
                    "model.layers.1.mlp.experts.down_proj",
                ],
                format=CompressionFormat.nvfp4_pack_quantized.value,
            )
        },
        ignore=["lm_head", "model.layers.0.mlp.experts"],
    )

    # linearize then repack the config: entries are restored exactly
    linearized = conv.update_config(
        QuantizationConfig.model_validate(packed_config.model_dump())
    )
    repacked = packer.update_config(linearized)

    assert repacked.ignore == packed_config.ignore
    assert repacked.config_groups["group_0"].targets == (
        packed_config.config_groups["group_0"].targets
    )


@pytest.mark.unit
def test_convert_checkpoint_linearize_pack_roundtrip(mock_3d_moe_checkpoint, tmp_path):
    """Linearizing then repacking a mock checkpoint restores it exactly."""
    src = mock_3d_moe_checkpoint
    # outputs live outside the source checkpoint so it stays pristine
    linearized_dir = tmp_path / "linearized"
    repacked_dir = tmp_path / "repacked"

    linearizer = MoEExpertLinearizer.from_pretrained(str(src))
    convert_checkpoint(src, linearized_dir, linearizer, device="cpu")

    packer = MoEExpertPacker.from_pretrained(str(linearized_dir))
    convert_checkpoint(str(linearized_dir), repacked_dir, packer, device="cpu")

    _assert_checkpoints_match(src, repacked_dir)


class _LinearizedMoEChecker(Converter):
    """
    Dummy converter chained after MoEExpertLinearizer: asserts that the
    tensors it receives really are linearized (one 2D tensor per expert, no
    stacked expert tensors left) and passes them through unchanged.
    """

    def __init__(self, num_experts: int):
        self.num_experts = num_experts

    def process(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        by_projection: dict[str, dict[int, torch.Tensor]] = {}
        for name, tensor in tensors.items():
            match = re.search(r"\.experts\.(\d+)\.", name)
            if match is None:
                # names mentioning experts without an index would mean the
                # routed experts are still stacked (shared_expert modules,
                # which do not match `.experts.`, are unaffected)
                assert not re.search(r"\.experts\.(?!\d)", name), name
                continue
            stacked = re.sub(r"\.experts\.\d+\.", ".experts.", name, count=1)
            by_projection.setdefault(stacked, {})[int(match.group(1))] = tensor

        assert by_projection, "no linearized expert tensors found"
        for stacked, experts in by_projection.items():
            assert sorted(experts) == list(range(self.num_experts)), stacked
            shapes = {tensor.shape for tensor in experts.values()}
            assert len(shapes) == 1, (stacked, shapes)
            for tensor in experts.values():
                assert tensor.ndim == 2, (stacked, tensor.shape)
        return tensors

    def update_config(self, config):
        return config

    def get_dependencies(self, weight_name: str) -> set[str]:
        return set()


@pytest.mark.integration
def test_linearize_then_pack_tiny_model_roundtrip(tmp_path):
    """
    Round trip a 3D packed tiny model from the inference-optimization
    tiny-models collection: linearize the experts, check with a dummy
    converter that the weights are in fact linearized, repack them with
    MoEExpertPacker, and verify the model is unchanged.
    """
    src = TINY_PACKED_MODEL_ID
    linearized_dir = tmp_path / "linearized"
    repacked_dir = tmp_path / "repacked"

    linearizer = MoEExpertLinearizer.from_pretrained(src)
    assert linearizer.num_experts == TINY_MODEL_NUM_EXPERTS

    # chain the dummy checker after the linearizer so the pipeline feeds it
    # the linearized tensors (on meta tensors during validation, then real
    # tensors during conversion)
    checker = _LinearizedMoEChecker(num_experts=linearizer.num_experts)
    convert_checkpoint(src, linearized_dir, [linearizer, checker], device="cpu")

    packer = MoEExpertPacker.from_pretrained(str(linearized_dir))
    convert_checkpoint(str(linearized_dir), repacked_dir, packer, device="cpu")

    _assert_checkpoints_match(src, repacked_dir)


def _assert_checkpoints_match(model_a, model_b):
    """Assert two checkpoints hold exactly the same tensors and config."""
    files_a = get_checkpoint_files(model_a)
    files_b = get_checkpoint_files(model_b)
    weights_a = get_weight_map(files_a)
    weights_b = get_weight_map(files_b)

    assert set(weights_a) == set(weights_b)

    for name in sorted(weights_a):
        with safe_open(files_a[weights_a[name]], framework="pt") as file_a:
            tensor_a = file_a.get_tensor(name)
        with safe_open(files_b[weights_b[name]], framework="pt") as file_b:
            tensor_b = file_b.get_tensor(name)
        assert tensor_a.shape == tensor_b.shape, name
        assert tensor_a.dtype == tensor_b.dtype, name
        assert torch.equal(tensor_a, tensor_b), name

    # non-quantization config fields come through untouched
    with open(files_a["config.json"]) as f:
        config_a = json.load(f)
    with open(files_b["config.json"]) as f:
        config_b = json.load(f)
    assert config_a == config_b
