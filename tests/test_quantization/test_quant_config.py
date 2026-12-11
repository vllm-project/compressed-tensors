# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from compressed_tensors.quantization import (
    DEFAULT_QUANTIZATION_FORMAT,
    DEFAULT_QUANTIZATION_METHOD,
    QuantizationArgs,
    QuantizationConfig,
    QuantizationScheme,
    QuantizationStatus,
)
from compressed_tensors.quantization.quant_config import (
    _map_to_checkpoint_names,
    copy_formats_after_compression,
    get_vllm_module_type,
)
from compressed_tensors.utils.consolidate import consolidate_module_names
from compressed_tensors.utils.match import match_name
from pydantic import ValidationError
from transformers import AutoModelForImageTextToText


def test_basic_config():
    config_groups = {"group_1": QuantizationScheme(targets=[])}
    config = QuantizationConfig(config_groups=config_groups)

    assert config.config_groups == config_groups
    assert config.quant_method == DEFAULT_QUANTIZATION_METHOD
    assert config.format == DEFAULT_QUANTIZATION_FORMAT
    assert config.quantization_status == QuantizationStatus.INITIALIZED
    assert config.global_compression_ratio is None
    assert isinstance(config.ignore, list) and len(config.ignore) == 0
    assert config.moe_sparsity_config is None


def test_config_with_moe_sparsity():
    from compressed_tensors.config import ExpertSparsityConfig, MoESparsityMethod

    config = QuantizationConfig(
        config_groups={"group_1": QuantizationScheme(targets=[])},
        moe_sparsity_config=ExpertSparsityConfig(
            method="prune", num_experts=[None, 129, 253]
        ),
    )
    assert isinstance(config.moe_sparsity_config, ExpertSparsityConfig)
    assert config.moe_sparsity_config.method == MoESparsityMethod.PRUNE

    # round-trips through dict (de)serialization
    restored = QuantizationConfig.model_validate(config.model_dump())
    assert isinstance(restored.moe_sparsity_config, ExpertSparsityConfig)
    assert restored.moe_sparsity_config.num_experts == [None, 129, 253]


def test_full_config():
    config_groups = {
        "group_1": QuantizationScheme(targets=[]),
        "group_2": QuantizationScheme(targets=[]),
    }
    global_compression_ratio = 3.5
    ignore = ["model.layers.0"]
    quantization_status = "compressed"

    config = QuantizationConfig(
        config_groups=config_groups,
        global_compression_ratio=global_compression_ratio,
        ignore=ignore,
        quantization_status=quantization_status,
    )
    assert config.config_groups == config_groups
    assert config.global_compression_ratio == global_compression_ratio
    assert config.ignore == ignore
    assert config.quantization_status == QuantizationStatus.COMPRESSED


def test_need_config_groups():
    with pytest.raises(ValidationError):
        _ = QuantizationScheme()


@pytest.mark.parametrize(
    "scheme_name",
    ["W8A8", "W8A16", "W4A16", "FP8"],
)
def test_load_scheme_from_preset(scheme_name: str):
    targets = ["Linear"]
    config = QuantizationConfig(config_groups={scheme_name: targets})

    assert scheme_name in config.config_groups
    assert isinstance(config.config_groups[scheme_name], QuantizationScheme)
    assert config.config_groups[scheme_name].targets == targets


def test_to_dict():
    """Test serialization of QuantizationConfig including format"""

    config_groups = {
        "group_1": QuantizationScheme(
            targets=["Linear"],
            weights=QuantizationArgs(num_bits=4, symmetric=True, group_size=128),
        ),
        "group_2": QuantizationScheme(
            targets=["Conv2d"],
            weights=QuantizationArgs(num_bits=8),
        ),
    }
    config = QuantizationConfig(
        config_groups=config_groups,
        global_compression_ratio=3.5,
        ignore=["model.layers.0"],
        quantization_status="compressed",
        format="int-quantized",
    )

    # Serialize to dict
    config_dict = config.to_dict()
    assert "config_groups" in config_dict
    assert config_dict["format"] == "int-quantized"
    assert config_dict["quantization_status"] == "compressed"

    # Deserialize from dict
    reloaded = QuantizationConfig.model_validate(config_dict)
    assert config == reloaded


@pytest.mark.parametrize(
    "model_id,hf_ignores,checkpoint_ignores",
    [
        pytest.param(
            "llava-hf/llava-interleave-qwen-0.5b-hf",
            [
                "lm_head",
                "model.vision_tower.encoder.layers.0.self_attn.q_proj",
                "model.multi_modal_projector.linear_1",
            ],
            [
                "lm_head",
                "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj",
                "multi_modal_projector.linear_1",
            ],
            id="llava",
        ),
        pytest.param(
            "google/gemma-4-12b-it",
            [
                "lm_head",
                "model.embed_vision.patch_dense",
                "model.embed_vision.multimodal_embedder.embedding_projection",
            ],
            [
                "lm_head",
                "model.vision_embedder.patch_dense",
                "model.embed_vision.embedding_projection",
            ],
            id="gemma4",
        ),
        pytest.param(
            "Qwen/Qwen2-VL-2B-Instruct",
            [
                "lm_head",
                "model.visual.merger.mlp.0",
            ],
            [
                "lm_head",
                "visual.merger.mlp.0",
            ],
            id="qwen2_vl",
        ),
    ],
)
def test_map_to_checkpoint_names(model_id, hf_ignores, checkpoint_ignores):
    """Load a real model and verify that HF module names in the ignore list
    are reverse-mapped to checkpoint key names.

    Uses ``device_map="meta"`` so no weights are materialised -- only the
    model structure and its ``_weight_conversions`` are needed.
    """
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.float16, device_map="meta", use_kernels=False
    )

    result = _map_to_checkpoint_names(model, hf_ignores)

    assert result == checkpoint_ignores


@pytest.mark.parametrize("conversion", ["none", "prefix", "weight"])
@pytest.mark.parametrize(
    "targets",
    [["runtime.0"], [r"re:^runtime\."], ["Linear"], ["Linear", r"re:^runtime\."]],
)
def test_export_preserves_targets_and_expands_checkpoint_ignores(conversion, targets):
    WeightRenaming = pytest.importorskip(
        "transformers.core_model_loading"
    ).WeightRenaming
    model = torch.nn.Module()
    model.runtime = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(33)])
    if conversion == "prefix":
        model._weight_conversions = [WeightRenaming("checkpoint.", "runtime.")]
    elif conversion == "weight":
        model._weight_conversions = [
            WeightRenaming(f"checkpoint.{i}.weight", f"runtime.{i}.weight")
            for i in range(33)
        ]
    scheme = QuantizationScheme(targets=targets, weights=QuantizationArgs(num_bits=8))
    model.runtime[0].quantization_scheme = scheme
    model.runtime[0].quantization_status = QuantizationStatus.FROZEN
    original_scheme = scheme.model_dump()

    exported = QuantizationConfig.from_pretrained(model)
    prefix = "runtime" if conversion == "none" else "checkpoint"
    expected_ignores = [f"{prefix}.{i}" for i in range(1, 33)]
    assert exported.ignore == expected_ignores
    assert exported.model_dump()["ignore"] == expected_ignores
    # "Linear" stays as written. A module path, a regex, or any other
    # class name is replaced by the checkpoint name of the module that
    # has it. The scheme on the module still has the targets the user wrote.
    if targets == ["Linear"]:
        expected_targets = list(targets)
    else:
        expected_targets = [f"{prefix}.0"]
    assert exported.config_groups["group_0"].targets == expected_targets
    assert scheme.model_dump() == original_scheme
    restored = QuantizationConfig.model_validate_json(exported.model_dump_json())
    assert restored.ignore == expected_ignores
    assert restored.config_groups["group_0"].targets == expected_targets
    assert QuantizationConfig.from_pretrained(model) == exported


def test_export_groups_each_scheme_object():
    model = torch.nn.Module()
    model.a = torch.nn.Linear(4, 4)
    model.b = torch.nn.Linear(4, 4)
    for module in (model.a, model.b):
        module.quantization_scheme = QuantizationScheme(
            targets=["Linear"], weights=QuantizationArgs(num_bits=8)
        )
        module.quantization_status = QuantizationStatus.FROZEN

    exported = QuantizationConfig.from_pretrained(model)

    # apply_quantization_config puts one scheme object on every module in a
    # group. Two separately built schemes stay two groups.
    assert list(exported.config_groups) == ["group_0", "group_1"]
    assert exported.config_groups["group_0"].targets == ["Linear"]
    assert exported.config_groups["group_1"].targets == ["Linear"]


def test_export_rewrites_renamed_toplevel_module():
    WeightRenaming = pytest.importorskip(
        "transformers.core_model_loading"
    ).WeightRenaming
    model = torch.nn.Module()
    model.output = torch.nn.Linear(4, 4)
    model._weight_conversions = [WeightRenaming("lm_head.", "output.")]
    scheme = QuantizationScheme(
        targets=["output"], weights=QuantizationArgs(num_bits=8)
    )
    model.output.quantization_scheme = scheme
    model.output.quantization_status = QuantizationStatus.FROZEN

    exported = QuantizationConfig.from_pretrained(model)

    assert exported.config_groups["group_0"].targets == ["lm_head"]
    assert exported.config_groups["group_0"] is not scheme
    assert scheme.targets == ["output"]


def test_export_keeps_class_targets_and_concrete_ignores():
    model = torch.nn.Module()
    model.runtime = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(4)])
    scheme = QuantizationScheme(
        targets=["Linear"], weights=QuantizationArgs(num_bits=8)
    )
    for index in (0, 1, 2):
        model.runtime[index].quantization_scheme = scheme
        model.runtime[index].quantization_status = QuantizationStatus.FROZEN

    exported = QuantizationConfig.from_pretrained(model)

    assert exported.config_groups["group_0"].targets == ["Linear"]
    assert exported.ignore == ["runtime.3"]
    assert scheme.targets == ["Linear"]
    # The saved group is the live scheme, so a format written at
    # compression time is the format in the config.
    assert exported.config_groups["group_0"] is scheme
    scheme.format = "int-quantized"
    assert exported.config_groups["group_0"].format == "int-quantized"


def test_export_folds_module_path_targets():
    WeightRenaming = pytest.importorskip(
        "transformers.core_model_loading"
    ).WeightRenaming
    model = torch.nn.Module()
    model.runtime = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(4)])
    model._weight_conversions = [WeightRenaming("checkpoint.", "runtime.")]
    scheme = QuantizationScheme(
        targets=["runtime.0", "runtime.1", "runtime.2"],
        weights=QuantizationArgs(num_bits=8),
    )
    for index in (0, 1, 2):
        model.runtime[index].quantization_scheme = scheme
        model.runtime[index].quantization_status = QuantizationStatus.FROZEN

    exported = QuantizationConfig.from_pretrained(model)

    assert exported.config_groups["group_0"].targets == [r"re:^checkpoint\.(?:0|1|2)\Z"]
    assert exported.ignore == ["checkpoint.3"]
    assert scheme.targets == ["runtime.0", "runtime.1", "runtime.2"]
    assert model.runtime[0].quantization_scheme is scheme


def test_export_folds_deepseek_v4_small_targets():
    # Shape of inference-optimization/DeepSeek-V4-Pro-3.7B-A3.4B-small:
    # 2 layers and 8 routed experts. The checkpoint names the shared down
    # projection w2. A class-name target such as Linear would stay Linear.
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList()
    shared_names = []
    expert_names = []
    for layer_idx in range(2):
        layer = torch.nn.Module()
        layer.ffn = torch.nn.Module()
        shared = torch.nn.Module()
        shared.w2 = torch.nn.Linear(4, 4)
        layer.ffn.shared_experts = shared
        experts = torch.nn.ModuleList()
        for expert_idx in range(8):
            expert = torch.nn.Module()
            expert.w1 = torch.nn.Linear(4, 4)
            experts.append(expert)
            expert_names.append(f"layers.{layer_idx}.ffn.experts.{expert_idx}.w1")
        layer.ffn.experts = experts
        model.layers.append(layer)
        shared_names.append(f"layers.{layer_idx}.ffn.shared_experts.w2")

    shared_scheme = QuantizationScheme(
        targets=list(shared_names), weights=QuantizationArgs(num_bits=8)
    )
    expert_scheme = QuantizationScheme(
        targets=list(expert_names), weights=QuantizationArgs(num_bits=4)
    )
    for layer in model.layers:
        layer.ffn.shared_experts.w2.quantization_scheme = shared_scheme
        layer.ffn.shared_experts.w2.quantization_status = QuantizationStatus.FROZEN
        for expert in layer.ffn.experts:
            expert.w1.quantization_scheme = expert_scheme
            expert.w1.quantization_status = QuantizationStatus.FROZEN

    exported = QuantizationConfig.from_pretrained(model)
    saved_targets = [group.targets for group in exported.config_groups.values()]

    assert [r"re:^layers\.(?:0|1)\.ffn\.shared_experts\.w2\Z"] in saved_targets
    assert [
        r"re:^layers\.(?:0|1)\.ffn\.experts\.(?:0|1|2|3|4|5|6|7)\.w1\Z"
    ] in saved_targets
    assert shared_scheme.targets == shared_names
    assert expert_scheme.targets == expert_names


def test_compression_records_format_on_folded_schemes():
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])
    attn = QuantizationScheme(
        targets=[r"re:.*\.0$"], weights=QuantizationArgs(num_bits=8, type="float")
    )
    mlp = QuantizationScheme(
        targets=[r"re:.*\.1$"], weights=QuantizationArgs(num_bits=4, type="float")
    )
    model.layers[0].quantization_scheme = attn
    model.layers[0].quantization_status = QuantizationStatus.FROZEN
    model.layers[1].quantization_scheme = mlp
    model.layers[1].quantization_status = QuantizationStatus.FROZEN

    exported = QuantizationConfig.from_pretrained(model)
    assert {group.format for group in exported.config_groups.values()} == {None}

    attn.format = "float-quantized"
    mlp.format = "nvfp4-pack-quantized"
    copy_formats_after_compression(exported, model)

    saved = {
        tuple(group.targets): group.format for group in exported.config_groups.values()
    }
    assert saved[("layers.0",)] == "float-quantized"
    assert saved[("layers.1",)] == "nvfp4-pack-quantized"


def test_get_vllm_module_type():
    assert get_vllm_module_type("ExpertMLP") == "ExpertMLP"
    assert get_vllm_module_type("ExpertMLPWithGate") == "ExpertMLPWithGate"
    assert get_vllm_module_type("ExpertMLPWithoutGate") == "ExpertMLPWithoutGate"
    assert get_vllm_module_type("Linear") == "Linear"
    assert get_vllm_module_type("DeepseekV4TopKRouter") == "Linear"
    assert get_vllm_module_type("DeepseekV4HashRouter") == "Linear"
    assert get_vllm_module_type("JetMoeTopKGating") == "Linear"
    assert get_vllm_module_type("DeepseekV4TopKGate") == "Linear"
    assert get_vllm_module_type("Qwen3NextGatedDeltaNet") == "Qwen3NextGatedDeltaNet"
    assert get_vllm_module_type("Qwen3NextRMSNormGated") == "Qwen3NextRMSNormGated"


def test_quantization_config_merge():
    config = QuantizationConfig(
        config_groups={
            "config_group_0": QuantizationScheme(
                targets=["re:.*self_attn.*"],
                weights=QuantizationArgs(num_bits=4, symmetric=True, group_size=128),
            )
        },
        ignore=["lm_head", "model.layers.0.mlp.gate_proj", "re:.*mtp.*"],
        quantization_status=QuantizationStatus.INITIALIZED,
    )

    new_config = QuantizationConfig(
        config_groups={
            "config_group_0": QuantizationScheme(
                targets=["re:.*mlp.*"],
                weights=QuantizationArgs(num_bits=8, symmetric=False, group_size=128),
            )
        },
        ignore=["lm_head"],
        quantization_status=QuantizationStatus.COMPRESSED,
    )

    config.merge(new_config)

    ordered_schemes = list(config.config_groups.values())
    assert len(ordered_schemes) == 2
    assert ordered_schemes[0].targets[0] == "re:.*self_attn.*"
    assert ordered_schemes[1].targets[0] == "re:.*mlp.*"

    # should strip out "model.layers.0.mlp.gate_proj" from ignore
    assert set(config.ignore) == set(["lm_head", "re:.*mtp.*"])

    assert config.quantization_status == QuantizationStatus.COMPRESSED


def _w4a16_config(target, format, scheme_format=None):
    return QuantizationConfig(
        config_groups={
            "config_group_0": QuantizationScheme(
                targets=[target],
                weights=QuantizationArgs(num_bits=4, symmetric=True, group_size=128),
                format=scheme_format,
            )
        },
        format=format,
        quantization_status=QuantizationStatus.COMPRESSED,
    )


@pytest.mark.parametrize("new_scheme_format", [None, "pack-quantized"])
def test_quantization_config_merge_keeps_global_format(new_scheme_format):
    # schemes without their own format use the config's global format, as in
    # checkpoints that only record a global format
    config = _w4a16_config("re:.*q_proj", "pack-quantized")
    new_config = _w4a16_config("re:.*k_proj", "pack-quantized", new_scheme_format)

    config.merge(new_config)

    assert config.format == "pack-quantized"
    QuantizationConfig.model_validate(config.model_dump())


def test_quantization_config_merge_mixed_keeps_scheme_formats():
    config = _w4a16_config("re:.*q_proj", "pack-quantized")
    new_config = _w4a16_config("re:.*k_proj", "naive-quantized", "naive-quantized")

    config.merge(new_config)

    assert config.format == "mixed-precision"
    formats = [scheme.format for scheme in config.config_groups.values()]
    assert formats == ["pack-quantized", "naive-quantized"]


def test_imatrix_mse_weight_observer_requires_calibration_data():
    from compressed_tensors.quantization import QuantizationArgs

    config = QuantizationConfig(
        config_groups={
            "group_1": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(observer="imatrix_mse"),
            )
        }
    )

    assert config.requires_calibration_data()


def test_default_weight_observer_does_not_require_calibration_data():
    from compressed_tensors.quantization import QuantizationArgs

    config = QuantizationConfig(
        config_groups={
            "group_1": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(),
            )
        }
    )

    assert not config.requires_calibration_data()


def _matched(pattern: str, names: list[str]) -> set[str]:
    return {name for name in names if match_name(name, pattern)}


def test_consolidate_module_names_keeps_single_name_and_regex():
    consolidated = consolidate_module_names(
        ["re:.*mtp.*", "lm_head", "model.layers.1.mlp.down_proj"]
    )

    assert consolidated == [
        "re:.*mtp.*",
        "lm_head",
        "model.layers.1.mlp.down_proj",
    ]


def test_consolidate_module_names_collapses_layer_rectangle():
    ignore = [f"model.layers.{i}.mlp.gate" for i in (0, 1)]
    consolidated = consolidate_module_names(ignore)

    assert consolidated == [r"re:^model\.layers\.(?:0|1)\.mlp\.gate\Z"]
    assert _matched(consolidated[0], ignore) == set(ignore)
    assert not match_name("model.layers.2.mlp.gate", consolidated[0])


def test_consolidate_module_names_lists_only_present_indexes():
    ignore = [f"model.layers.{i}.mlp.gate" for i in (1, 2, 3)]
    universe = [f"model.layers.{i}.mlp.gate" for i in range(4)]
    consolidated = consolidate_module_names(ignore)

    assert consolidated == [r"re:^model\.layers\.(?:1|2|3)\.mlp\.gate\Z"]
    assert _matched(consolidated[0], universe) == set(ignore)


def test_consolidate_module_names_alternates_diagonal_experts():
    universe = [
        f"layers.{layer}.experts.{expert}.gate"
        for layer in range(2)
        for expert in range(2)
    ]
    ignore = ["layers.0.experts.0.gate", "layers.1.experts.1.gate"]
    consolidated = consolidate_module_names(ignore)

    assert consolidated == [
        "re:^(?:layers\\.0\\.experts\\.0\\.gate|layers\\.1\\.experts\\.1\\.gate)\\Z"
    ]
    assert _matched(consolidated[0], universe) == set(ignore)


def test_consolidate_module_names_collapses_expert_rectangle():
    ignore = [
        f"layers.{layer}.experts.{expert}.gate"
        for layer in range(2)
        for expert in range(2)
    ]
    consolidated = consolidate_module_names(ignore)

    assert consolidated == [r"re:^layers\.(?:0|1)\.experts\.(?:0|1)\.gate\Z"]
    assert _matched(consolidated[0], ignore) == set(ignore)
