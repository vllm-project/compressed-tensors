# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import torch
from compressed_tensors.entrypoints.convert.converters.moe_expert_packer import (
    MoEExpertPacker,
)
from safetensors import safe_open
from safetensors.torch import save_file


NUM_EXPERTS = 4
OUT = 6
IN = 8
PROJS = ("gate_proj", "up_proj", "down_proj")
PARAM_SHAPES = {
    "weight_packed": (OUT, IN // 2),
    "weight_scale": (OUT, IN // 16 if IN // 16 else 1),
    "weight_global_scale": (1,),
    "input_global_scale": (1,),
}


def _expert_name(layer, expert, proj, param):
    return f"model.layers.{layer}.mlp.experts.{expert}.{proj}.{param}"


def _stacked_name(layer, proj, param):
    return f"model.layers.{layer}.mlp.experts.{proj}.{param}"


@pytest.fixture
def mock_2d_moe_checkpoint(tmp_path):
    """Mock 2D (linearized) NVFP4 MoE checkpoint: one tensor per expert."""
    tensors = {}
    for layer in (0, 1):
        for expert in range(NUM_EXPERTS):
            for proj in PROJS:
                for param, shape in PARAM_SHAPES.items():
                    dtype = torch.uint8 if param == "weight_packed" else torch.float32
                    # value encodes the expert index so stack ordering is checkable
                    tensors[_expert_name(layer, expert, proj, param)] = torch.full(
                        shape, float(expert + 1)
                    ).to(dtype)
        tensors[f"model.layers.{layer}.mlp.gate.weight"] = torch.randn(NUM_EXPERTS, IN)
    tensors["model.embed_tokens.weight"] = torch.randn(10, IN)

    save_file(tensors, str(tmp_path / "model.safetensors"))
    with open(tmp_path / "config.json", "w") as f:
        json.dump({"num_experts": NUM_EXPERTS, "model_type": "test"}, f)
    return tmp_path


def _load(path):
    with safe_open(str(path / "model.safetensors"), framework="pt") as f:
        return {name: f.get_tensor(name) for name in f.keys()}


@pytest.mark.unit
def test_from_pretrained_groups(mock_2d_moe_checkpoint):
    conv = MoEExpertPacker.from_pretrained(str(mock_2d_moe_checkpoint))

    # 2 layers * 3 projections * 4 params
    assert len(conv.groups) == 2 * len(PROJS) * len(PARAM_SHAPES)

    # members are ordered by ascending expert index, with the index stripped
    members = conv.groups[_stacked_name(0, "gate_proj", "weight_packed")]
    assert members == [
        _expert_name(0, e, "gate_proj", "weight_packed") for e in range(NUM_EXPERTS)
    ]


@pytest.mark.unit
def test_from_pretrained_no_match_raises(mock_2d_moe_checkpoint):
    with pytest.raises(ValueError, match="No tensors matched"):
        MoEExpertPacker.from_pretrained(
            str(mock_2d_moe_checkpoint), expert_pattern=r"\.nonexistent\."
        )


@pytest.mark.unit
def test_get_dependencies_only_anchor(mock_2d_moe_checkpoint):
    conv = MoEExpertPacker.from_pretrained(str(mock_2d_moe_checkpoint))

    # the anchor (down_proj is plain-stacked) pulls in its other experts
    anchor = _expert_name(0, 0, "down_proj", "weight_packed")
    assert conv.get_dependencies(anchor) == {
        _expert_name(0, e, "down_proj", "weight_packed") for e in range(1, NUM_EXPERTS)
    }

    # non-anchor experts and unrelated tensors declare nothing
    non_anchor = _expert_name(0, 2, "down_proj", "weight_packed")
    assert conv.get_dependencies(non_anchor) == set()
    assert conv.get_dependencies("model.embed_tokens.weight") == set()


@pytest.mark.unit
def test_process_stacks_experts_in_order(mock_2d_moe_checkpoint):
    conv = MoEExpertPacker.from_pretrained(str(mock_2d_moe_checkpoint))
    result = conv.process(_load(mock_2d_moe_checkpoint))

    out = result[_stacked_name(0, "down_proj", "weight_packed")]
    assert out.shape == (NUM_EXPERTS, OUT, IN // 2)
    for e in range(NUM_EXPERTS):
        # expert e was filled with (e + 1); stacking must preserve order
        assert torch.all(out[e] == float(e + 1))

    # scalar per-expert qparam becomes [E, 1]
    assert result[_stacked_name(0, "down_proj", "weight_global_scale")].shape == (
        NUM_EXPERTS,
        1,
    )

    # sources are consumed; non-expert tensors pass through untouched
    assert _expert_name(0, 0, "down_proj", "weight_packed") not in result
    assert "model.embed_tokens.weight" in result
    assert "model.layers.0.mlp.gate.weight" in result


@pytest.mark.unit
def test_fuse_gate_up(mock_2d_moe_checkpoint):
    """gate and up fuse into gate_up_proj, concatenated along the output dim."""
    conv = MoEExpertPacker.from_pretrained(str(mock_2d_moe_checkpoint))
    assert conv.fuse_gate_up

    # the gate anchor pulls in every gate AND up expert tensor
    anchor = _expert_name(0, 0, "gate_proj", "weight_packed")
    assert conv.get_dependencies(anchor) == {
        _expert_name(0, e, "gate_proj", "weight_packed") for e in range(1, NUM_EXPERTS)
    } | {_expert_name(0, e, "up_proj", "weight_packed") for e in range(NUM_EXPERTS)}

    result = conv.process(_load(mock_2d_moe_checkpoint))

    out = result[_stacked_name(0, "gate_up_proj", "weight_packed")]
    assert out.shape == (NUM_EXPERTS, 2 * OUT, IN // 2)
    for e in range(NUM_EXPERTS):
        assert torch.all(out[e] == float(e + 1))

    # scalar per-expert qparams fuse to [E, 2] (gate, then up)
    assert result[_stacked_name(0, "gate_up_proj", "weight_global_scale")].shape == (
        NUM_EXPERTS,
        2,
    )
    # the separate gate_proj / up_proj outputs no longer exist
    assert _stacked_name(0, "gate_proj", "weight_packed") not in result
    assert _stacked_name(0, "up_proj", "weight_packed") not in result


@pytest.mark.unit
def test_no_fuse_keeps_projections_separate(mock_2d_moe_checkpoint):
    conv = MoEExpertPacker.from_pretrained(
        str(mock_2d_moe_checkpoint), fuse_gate_up=False
    )
    result = conv.process(_load(mock_2d_moe_checkpoint))

    # each projection stacks independently, no gate_up_proj output
    for proj in PROJS:
        assert result[_stacked_name(0, proj, "weight_packed")].shape == (
            NUM_EXPERTS,
            OUT,
            IN // 2,
        )
    assert _stacked_name(0, "gate_up_proj", "weight_packed") not in result


@pytest.mark.unit
def test_process_raises_on_missing_member(mock_2d_moe_checkpoint):
    conv = MoEExpertPacker.from_pretrained(str(mock_2d_moe_checkpoint))
    tensors = _load(mock_2d_moe_checkpoint)
    # drop one non-anchor member while keeping its anchor
    del tensors[_expert_name(0, 1, "gate_proj", "weight_packed")]

    with pytest.raises(ValueError, match="missing expert tensors"):
        conv.process(tensors)


@pytest.mark.unit
def test_validate_is_meta_safe(mock_2d_moe_checkpoint):
    conv = MoEExpertPacker.from_pretrained(str(mock_2d_moe_checkpoint))
    meta = {
        name: torch.empty(t.shape, dtype=t.dtype, device="meta")
        for name, t in _load(mock_2d_moe_checkpoint).items()
    }

    result = conv.validate(meta)

    fused = result[_stacked_name(0, "gate_up_proj", "weight_packed")]
    assert fused.shape == (NUM_EXPERTS, 2 * OUT, IN // 2)
    assert all(t.device.type == "meta" for t in result.values())


@pytest.mark.unit
def test_update_config_rewrites_expert_ignore(mock_2d_moe_checkpoint):
    from compressed_tensors.config import CompressionFormat
    from compressed_tensors.quantization import QuantizationConfig, QuantizationScheme
    from compressed_tensors.quantization.quant_scheme import NVFP4

    conv = MoEExpertPacker.from_pretrained(str(mock_2d_moe_checkpoint))

    assert conv.update_config(None) is None

    config = QuantizationConfig(
        config_groups={
            "group_0": QuantizationScheme(
                **NVFP4,
                targets=["Linear"],
                format=CompressionFormat.nvfp4_pack_quantized.value,
            )
        },
        ignore=[
            "lm_head",
            "model.layers.0.mlp.experts.0.gate_proj",
            "model.layers.0.mlp.experts.0.up_proj",
            "model.layers.0.mlp.experts.0.down_proj",
            "model.layers.1.mlp.experts.3.down_proj",
            "re:.*mlp\\.experts\\.\\d+\\.gate_proj",
        ],
    )

    out = conv.update_config(config)

    assert out is config  # mutated + returned
    assert out.ignore == [
        "lm_head",
        # all projections of layer 0 expert 0 collapse to one entry
        "model.layers.0.mlp.experts",
        "model.layers.1.mlp.experts",
        # regex entries are left untouched
        "re:.*mlp\\.experts\\.\\d+\\.gate_proj",
    ]


@pytest.mark.unit
def test_update_config_remaps_expert_targets():
    from compressed_tensors.config import CompressionFormat
    from compressed_tensors.quantization import QuantizationConfig, QuantizationScheme
    from compressed_tensors.quantization.quant_scheme import NVFP4

    conv = MoEExpertPacker(
        expert_pattern=r"\.experts\.\d+\.", groups={}, fuse_gate_up=True
    )

    config = QuantizationConfig(
        config_groups={
            "group_0": QuantizationScheme(
                **NVFP4,
                targets=[
                    "Linear",
                    "model.layers.0.mlp.experts.0.gate_proj",
                    "model.layers.0.mlp.experts.0.up_proj",
                    "model.layers.0.mlp.experts.1.down_proj",
                    "re:.*mlp\\.experts\\.\\d+\\.gate_proj",
                ],
                format=CompressionFormat.nvfp4_pack_quantized.value,
            )
        }
    )

    out = conv.update_config(config)

    assert out.config_groups["group_0"].targets == [
        "Linear",
        # fused gate/up experts collapse to one packed target
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
        # regex entries are left untouched
        "re:.*mlp\\.experts\\.\\d+\\.gate_proj",
    ]


@pytest.mark.unit
def test_convert_checkpoint_shard_of_only_dependencies(mock_2d_moe_checkpoint):
    """
    Experts of one layer span multiple shards; a shard holding only non-anchor
    (dependency) tensors must convert cleanly, its tensors written by the
    anchor tensors' jobs.
    """
    from compressed_tensors.entrypoints.convert import convert_checkpoint

    src = mock_2d_moe_checkpoint
    with safe_open(str(src / "model.safetensors"), framework="pt") as f:
        tensors = {name: f.get_tensor(name) for name in f.keys()}

    # anchor tensors (expert 0 + everything non-expert) vs dependency-only tensors
    anchors = {
        name: t
        for name, t in tensors.items()
        if ".experts." not in name or ".experts.0." in name
    }
    dependencies = {name: t for name, t in tensors.items() if name not in anchors}
    assert dependencies

    (src / "model.safetensors").unlink()
    save_file(anchors, str(src / "model-00001.safetensors"))
    save_file(dependencies, str(src / "model-00002.safetensors"))
    index = {
        "metadata": {"total_size": 0},
        "weight_map": {
            name: (
                "model-00001.safetensors"
                if name in anchors
                else "model-00002.safetensors"
            )
            for name in tensors
        },
    }
    with open(src / "model.safetensors.index.json", "w") as f:
        json.dump(index, f)

    save_dir = src / "out"
    conv = MoEExpertPacker.from_pretrained(str(src))
    convert_checkpoint(src, save_dir, conv)

    with open(save_dir / "model.safetensors.index.json") as f:
        final_map = json.load(f)["weight_map"]

    # every per-expert tensor is replaced by its packed counterpart
    for layer in (0, 1):
        for proj in ("gate_up_proj", "down_proj"):
            for param in PARAM_SHAPES:
                assert _stacked_name(layer, proj, param) in final_map
    assert not any(
        ".experts." in name and name.rsplit(".experts.", 1)[1][0].isdigit()
        for name in final_map
    )

    # each packed tensor lives in the shard the index claims, stacked over experts
    for name, shard in final_map.items():
        if ".experts.gate_up_proj." in name or ".experts.down_proj." in name:
            with safe_open(str(save_dir / shard), framework="pt") as f:
                assert f.get_slice(name).get_shape()[0] == NUM_EXPERTS


@pytest.mark.unit
def test_already_packed_raises(tmp_path):
    # a 3D weight_packed that still name-matches the per-expert pattern
    tensors = {
        "model.layers.0.mlp.experts.0.gate_proj.weight_packed": torch.zeros(
            NUM_EXPERTS, OUT, IN // 2, dtype=torch.uint8
        )
    }
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with open(tmp_path / "config.json", "w") as f:
        json.dump({"num_experts": NUM_EXPERTS, "model_type": "test"}, f)

    with pytest.raises(ValueError, match="already"):
        MoEExpertPacker.from_pretrained(str(tmp_path))


@pytest.mark.unit
def test_consolidate_module_names():
    from compressed_tensors.utils.consolidate import consolidate_module_names

    # single name stays a literal
    assert consolidate_module_names(["lm_head"]) == ["lm_head"]

    # a rectangle of numeric indexes collapses into one anchored regex naming
    # exactly the indexes present
    (out,) = consolidate_module_names(
        [f"model.layers.{i}.mlp.experts.gate_up_proj" for i in range(40)]
    )
    assert (
        out
        == r"re:^model\.layers\.(?:0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|"
        r"20|21|22|23|24|25|26|27|28|29|30|31|32|33|34|35|36|37|38|39)"
        r"\.mlp\.experts\.gate_up_proj\Z"
    )

    # a full rectangle over two numeric columns compresses both
    (out,) = consolidate_module_names(
        [f"layers.{layer}.experts.{e}.gate_proj" for layer in (0, 1) for e in (0, 1)]
    )
    assert out == r"re:^layers\.(?:0|1)\.experts\.(?:0|1)\.gate_proj\Z"

    # a diagonal is not a rectangle and stays an alternation that cannot
    # over-match the other corners
    (out,) = consolidate_module_names(
        ["layers.0.experts.0.gate_proj", "layers.1.experts.1.gate_proj"]
    )
    assert out == (
        r"re:^(?:layers\.0\.experts\.0\.gate_proj"
        r"|layers\.1\.experts\.1\.gate_proj)\Z"
    )


@pytest.mark.unit
def test_update_config_rewrites_regex_expert_targets(mock_2d_moe_checkpoint):
    from compressed_tensors.config import CompressionFormat
    from compressed_tensors.quantization import QuantizationConfig, QuantizationScheme
    from compressed_tensors.quantization.quant_scheme import NVFP4

    conv = MoEExpertPacker.from_pretrained(str(mock_2d_moe_checkpoint))

    config = QuantizationConfig(
        config_groups={
            "group_0": QuantizationScheme(
                **NVFP4,
                targets=[
                    # the style used by the published NVFP4/MXFP4 checkpoints:
                    # one regex per projection enumerating every expert
                    r"re:^model\.layers\.(?:0|1)\.mlp\.experts\.(?:0|1|2|3)\.up_proj\Z",
                    r"re:^model\.layers\.(?:0|1)\.mlp\."
                    r"experts\.(?:0|1|2|3)\.gate_proj\Z",
                    r"re:^model\.layers\.(?:0|1)\.mlp\."
                    r"experts\.(?:0|1|2|3)\.down_proj\Z",
                    r"re:.*self_attn.*",
                ],
                format=CompressionFormat.nvfp4_pack_quantized.value,
            )
        }
    )

    out = conv.update_config(config)

    assert out.config_groups["group_0"].targets == [
        # gate and up fuse, so both per-expert regexes collapse to one entry
        r"re:^model\.layers\.(?:0|1)\.mlp\.experts\.gate_up_proj\Z",
        r"re:^model\.layers\.(?:0|1)\.mlp\.experts\.down_proj\Z",
        # non-expert regex is untouched
        r"re:.*self_attn.*",
    ]


@pytest.mark.unit
def test_update_config_regex_target_keeps_non_expert_coverage(
    mock_2d_moe_checkpoint,
):
    from compressed_tensors.config import CompressionFormat
    from compressed_tensors.quantization import QuantizationConfig, QuantizationScheme
    from compressed_tensors.quantization.quant_scheme import NVFP4

    conv = MoEExpertPacker.from_pretrained(str(mock_2d_moe_checkpoint))

    # one regex covering both an expert module and a non-expert module
    # (model.layers.0.mlp.gate exists in the mock checkpoint)
    mixed = (
        r"re:^(?:model\.layers\.0\.mlp\.experts\.0\.gate_proj"
        r"|model\.layers\.0\.mlp\.gate)\Z"
    )
    config = QuantizationConfig(
        config_groups={
            "group_0": QuantizationScheme(
                **NVFP4,
                targets=["re:.*mlp\\.experts\\.\\d+\\.gate_proj", mixed],
                format=CompressionFormat.nvfp4_pack_quantized.value,
            )
        }
    )

    out = conv.update_config(config)

    assert out.config_groups["group_0"].targets == [
        # regex with broad expert coverage maps to the packed module
        r"re:^model\.layers\.(?:0|1)\.mlp\.experts\.gate_up_proj\Z",
        # expert match split out to its packed name (single name, literal)
        "model.layers.0.mlp.experts.gate_up_proj",
        # non-expert remainder preserved exactly (single name, literal)
        "model.layers.0.mlp.gate",
    ]


@pytest.mark.unit
def test_update_config_regex_target_matching_nothing_unchanged(
    mock_2d_moe_checkpoint,
):
    from compressed_tensors.config import CompressionFormat
    from compressed_tensors.quantization import QuantizationConfig, QuantizationScheme
    from compressed_tensors.quantization.quant_scheme import NVFP4

    conv = MoEExpertPacker.from_pretrained(str(mock_2d_moe_checkpoint))

    config = QuantizationConfig(
        config_groups={
            "group_0": QuantizationScheme(
                **NVFP4,
                targets=[r"re:^model\.layers\.\d+\.self_attn\.q_proj\Z"],
                format=CompressionFormat.nvfp4_pack_quantized.value,
            )
        }
    )

    out = conv.update_config(config)

    assert out.config_groups["group_0"].targets == [
        r"re:^model\.layers\.\d+\.self_attn\.q_proj\Z"
    ]


@pytest.mark.unit
def test_update_config_regex_targets_not_fused(mock_2d_moe_checkpoint):
    from compressed_tensors.config import CompressionFormat
    from compressed_tensors.quantization import QuantizationConfig, QuantizationScheme
    from compressed_tensors.quantization.quant_scheme import NVFP4

    conv = MoEExpertPacker.from_pretrained(
        str(mock_2d_moe_checkpoint), fuse_gate_up=False
    )

    config = QuantizationConfig(
        config_groups={
            "group_0": QuantizationScheme(
                **NVFP4,
                targets=[
                    r"re:^model\.layers\.(?:0|1)\.mlp\.experts\.(?:0|1|2|3)\.up_proj\Z",
                    r"re:^model\.layers\.(?:0|1)\.mlp\."
                    r"experts\.(?:0|1|2|3)\.gate_proj\Z",
                ],
                format=CompressionFormat.nvfp4_pack_quantized.value,
            )
        }
    )

    out = conv.update_config(config)

    assert out.config_groups["group_0"].targets == [
        r"re:^model\.layers\.(?:0|1)\.mlp\.experts\.up_proj\Z",
        r"re:^model\.layers\.(?:0|1)\.mlp\.experts\.gate_proj\Z",
    ]


@pytest.mark.unit
@pytest.mark.parametrize("fuse_gate_up", [True, False])
@pytest.mark.parametrize("symmetric", [True, False])
def test_pack_quantized_weight_shape_roundtrip_and_meta(fuse_gate_up, symmetric):
    """Pack-quantized (e.g. W4A16) experts must rebuild 1D [E, out, in]
    weight_shape so PackedQuantizationCompressor.decompress round-trips."""
    from compressed_tensors.compressors.pack_quantized.base import (
        PackedQuantizationCompressor,
    )
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
    from compressed_tensors.quantization.utils.helpers import calculate_qparams

    torch.manual_seed(0)
    args = QuantizationArgs(
        num_bits=4,
        type="int",
        symmetric=symmetric,
        strategy="group",
        group_size=32,
    )
    scheme = QuantizationScheme(targets=["Linear"], weights=args)

    num_experts = 3
    out_dim, in_dim = 8, 64
    tensors = {}
    groups = {}
    expected_decompressed = {proj: [] for proj in PROJS}

    for e in range(num_experts):
        for proj in PROJS:
            cur_out = in_dim if proj == "down_proj" else out_dim
            cur_in = out_dim if proj == "down_proj" else in_dim
            if proj == "down_proj":
                # keep in_dim >= group_size (64 -> 64)
                cur_out, cur_in = 16, 64
            w = torch.randn(cur_out, cur_in)
            grouped = w.reshape(cur_out, cur_in // 32, 32)
            scale, zp = calculate_qparams(grouped.amin(-1), grouped.amax(-1), args)
            raw_sd = {"weight": w, "weight_scale": scale}
            if not symmetric:
                raw_sd["weight_zero_point"] = zp
            comp = PackedQuantizationCompressor.compress(raw_sd, scheme)
            decomp_single = PackedQuantizationCompressor.decompress(comp, scheme)[
                "weight"
            ]
            expected_decompressed[proj].append(decomp_single)
            for k, v in comp.items():
                full_name = f"mlp.experts.{e}.{proj}.{k}"
                tensors[full_name] = v
                groups.setdefault(f"mlp.experts.{proj}.{k}", []).append(full_name)

    packer = MoEExpertPacker(r"\.experts\.\d+\.", groups, fuse_gate_up=fuse_gate_up)

    # Validate meta-tensor path produces 1D (3,) meta weight_shape
    meta_tensors = {
        k: torch.empty(v.shape, dtype=v.dtype, device="meta")
        for k, v in tensors.items()
    }
    meta_out = packer.validate(meta_tensors)
    assert all(v.device.type == "meta" for v in meta_out.values())
    if fuse_gate_up:
        assert meta_out["mlp.experts.gate_up_proj.weight_shape"].shape == (3,)
    else:
        assert meta_out["mlp.experts.gate_proj.weight_shape"].shape == (3,)

    # Full pack + decompress round-trip
    packed_out = packer.process(tensors)
    if fuse_gate_up:
        assert packed_out["mlp.experts.gate_up_proj.weight_shape"].tolist() == [
            num_experts,
            2 * out_dim,
            in_dim,
        ]
        gate_up_sd = {
            k.rsplit(".", 1)[1]: v
            for k, v in packed_out.items()
            if k.startswith("mlp.experts.gate_up_proj.")
        }
        actual_gate_up = PackedQuantizationCompressor.decompress(gate_up_sd, scheme)[
            "weight"
        ]
        expected_gate_up = torch.cat(
            [
                torch.stack(expected_decompressed["gate_proj"]),
                torch.stack(expected_decompressed["up_proj"]),
            ],
            dim=1,
        )
        assert torch.equal(actual_gate_up, expected_gate_up)
    else:
        for proj in ("gate_proj", "up_proj"):
            assert packed_out[f"mlp.experts.{proj}.weight_shape"].tolist() == [
                num_experts,
                out_dim,
                in_dim,
            ]
            proj_sd = {
                k.rsplit(".", 1)[1]: v
                for k, v in packed_out.items()
                if k.startswith(f"mlp.experts.{proj}.")
            }
            actual = PackedQuantizationCompressor.decompress(proj_sd, scheme)["weight"]
            assert torch.equal(actual, torch.stack(expected_decompressed[proj]))

    assert packed_out["mlp.experts.down_proj.weight_shape"].tolist() == [
        num_experts,
        16,
        64,
    ]
    down_sd = {
        k.rsplit(".", 1)[1]: v
        for k, v in packed_out.items()
        if k.startswith("mlp.experts.down_proj.")
    }
    actual_down = PackedQuantizationCompressor.decompress(down_sd, scheme)["weight"]
    assert torch.equal(actual_down, torch.stack(expected_decompressed["down_proj"]))


@pytest.mark.unit
def test_pack_quantized_weight_shape_mismatch_raises():
    groups = {
        "mlp.experts.gate_proj.weight_shape": [
            "mlp.experts.0.gate_proj.weight_shape",
            "mlp.experts.1.gate_proj.weight_shape",
        ],
        "mlp.experts.up_proj.weight_shape": [
            "mlp.experts.0.up_proj.weight_shape",
            "mlp.experts.1.up_proj.weight_shape",
        ],
    }
    packer = MoEExpertPacker(r"\.experts\.\d+\.", groups, fuse_gate_up=True)

    # Disagreement across experts within the same projection
    bad_experts = {
        "mlp.experts.0.gate_proj.weight_shape": torch.tensor([8, 64]),
        "mlp.experts.1.gate_proj.weight_shape": torch.tensor([16, 64]),
        "mlp.experts.0.up_proj.weight_shape": torch.tensor([8, 64]),
        "mlp.experts.1.up_proj.weight_shape": torch.tensor([8, 64]),
    }
    with pytest.raises(ValueError, match="weight_shape mismatch"):
        packer.process(bad_experts)

    # Disagreement on in_features across fused gate_proj and up_proj
    bad_fused_in = {
        "mlp.experts.0.gate_proj.weight_shape": torch.tensor([8, 64]),
        "mlp.experts.1.gate_proj.weight_shape": torch.tensor([8, 64]),
        "mlp.experts.0.up_proj.weight_shape": torch.tensor([8, 32]),
        "mlp.experts.1.up_proj.weight_shape": torch.tensor([8, 32]),
    }
    with pytest.raises(ValueError, match="in_features"):
        packer.process(bad_fused_in)
