# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import torch
from compressed_tensors.entrypoints.convert.converters import Converter
from compressed_tensors.quantization import QuantizationConfig
from compressed_tensors.utils.moe import find_expert_index, find_expert_module
from compressed_tensors.utils.safetensors_load import (
    get_checkpoint_files,
    get_weight_map,
)
from loguru import logger
from safetensors import safe_open

from .moe_expert_packer_helpers import GATE_PROJ, GATE_UP_PROJ, UP_PROJ, replace_segment


__all__ = ["MoEExpertLinearizer"]


@dataclass
class SplitTensor:
    """
    A single stacked (packed) source tensor and the per-expert (linearized)
    tensors it is split into.

    :param name: packed source tensor name, e.g.
        ``model.layers.0.mlp.experts.gate_up_proj.weight_packed``
    :param module: expert module path, the prefix the expert index is
        inserted after, e.g. ``model.layers.0.mlp.experts``
    :param num_experts: number of experts stacked along dim 0
    :param outputs: linearized output tensor names, ordered by expert index;
        a split ``gate_up_proj`` contributes a (gate, up) pair per expert
    :param fused_gate_up: whether outputs come in (gate, up) pairs, split
        along the output-feature dim of the packed tensor
    """

    name: str
    module: str
    num_experts: int
    outputs: list[str]
    fused_gate_up: bool


class MoEExpertLinearizer(Converter):
    """
    Split stacked (3D "packed") MoE expert weights into per-expert (2D
    "linearized") tensors. Inverse of :class:`MoEExpertPacker`.

    Fused/grouped MoE kernels expect a single 3D tensor per projection, with
    the expert index promoted to a leading dimension::

        model.layers.0.mlp.experts.gate_proj.weight_packed           [E, out, in]

    Some checkpoints and quantization flows instead store each expert as its
    own module, so an ``E``-expert MoE layer produces ``E`` separate 2D
    tensors per projection::

        model.layers.0.mlp.experts.{0..E-1}.gate_proj.weight_packed  [out, in]

    Every stacked tensor is split along dim 0 (the expert axis), including
    the accompanying quantization params (``weight_scale``,
    ``weight_global_scale``, ...), so an ``[E, 1]`` scale becomes ``[1]``.
    The quantization format is unchanged. The config ``ignore`` list and
    scheme ``targets`` are rewritten: entries naming packed expert modules
    expand to their per-expert equivalents (see :meth:`update_config`).

    With ``split_gate_up`` (the default), each packed ``gate_up_proj``
    tensor ``[E, 2*out, in]`` is additionally split in half along the
    output-feature dim into per-expert ``gate_proj`` and ``up_proj`` tensors
    ``[out, in]`` (gate rows first), exactly inverting
    :class:`MoEExpertPacker`'s ``fuse_gate_up``. Pass ``False`` to keep the
    fused projection, or for layouts that do not stack the gate and up
    halves along dim 1.

    :param expert_pattern: regex matching packed expert tensor names
    :param packed_names: packed tensor names to split, each holding one
        stacked tensor per projection. Built by :meth:`from_pretrained`.
    :param num_experts: number of experts stacked along dim 0 of every
        packed tensor
    :param split_gate_up: whether to split fused ``gate_up_proj`` tensors
        into ``gate_proj`` and ``up_proj``
    """

    def __init__(
        self,
        expert_pattern: str,
        packed_names: list[str],
        num_experts: int,
        split_gate_up: bool = True,
    ):
        self.expert_pattern = re.compile(expert_pattern)
        self.packed_names = list(packed_names)
        self.num_experts = num_experts
        self.split_gate_up = split_gate_up

        self.splits = build_split_tensors(self.packed_names, num_experts, split_gate_up)
        self._by_source = {split.name: split for split in self.splits}
        # expert module path -> per-expert module names, for config rewriting
        self._module_outputs = build_module_outputs(self.splits)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | os.PathLike,
        expert_pattern: str = r"\.experts\.",
        split_gate_up: bool = True,
    ) -> MoEExpertLinearizer:
        """
        Build the converter by scanning the checkpoint weight map for stacked
        experts and reading the expert count from dim 0 of each matched
        tensor.

        Tensors matching ``expert_pattern`` are split along dim 0, with the
        expert index inserted after the expert module segment of each name
        (e.g. ``...mlp.experts.gate_proj.weight`` becomes
        ``...mlp.experts.0.gate_proj.weight``).

        :param model_name_or_path: HuggingFace stub or local checkpoint path
        :param expert_pattern: regex matching packed expert tensor names
        :param split_gate_up: whether to split fused ``gate_up_proj``
            tensors into ``gate_proj`` and ``up_proj``
        """
        expert_re = re.compile(expert_pattern)
        model_files = get_checkpoint_files(model_name_or_path)
        weight_map = get_weight_map(model_files)

        packed_names = sorted(n for n in weight_map if expert_re.search(n))
        if not packed_names:
            raise ValueError(f"No tensors matched expert_pattern {expert_pattern!r}")

        for name in packed_names:
            if find_expert_index(name.split(".")) is not None:
                raise ValueError(
                    f"Expert tensor {name} already carries an expert index; "
                    "experts appear to be linearized already, nothing to split."
                )

        num_experts = _read_num_experts(
            packed_names, weight_map, model_files, split_gate_up
        )

        logger.info(
            f"Found {len(packed_names)} packed expert tensor(s) to linearize "
            f"across {num_experts} experts"
            + (
                " (splitting gate_up_proj into gate_proj + up_proj)"
                if split_gate_up
                else ""
            )
        )
        return cls(expert_pattern, packed_names, num_experts, split_gate_up)

    def process(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}

        for name, tensor in tensors.items():
            split = self._by_source.get(name)
            if split is None:
                result[name] = tensor
                continue

            if tensor.shape[0] != split.num_experts:
                raise ValueError(
                    f"Cannot linearize {name}: holds {tensor.shape[0]} experts, "
                    f"expected {split.num_experts}"
                )
            if split.fused_gate_up:
                if tensor.ndim < 2 or tensor.shape[1] % 2 != 0:
                    raise ValueError(
                        f"Cannot split fused expert tensor {name} of shape "
                        f"{tuple(tensor.shape)}: expected the gate and up "
                        "halves stacked along dim 1 (e.g. [num_experts, 2*out, in]). "
                        "Pass split_gate_up=False to keep gate_up_proj fused."
                    )
                half = tensor.shape[1] // 2
                for index in range(split.num_experts):
                    gate, up = split.outputs[2 * index : 2 * index + 2]
                    result[gate] = tensor[index, :half].contiguous()
                    result[up] = tensor[index, half:].contiguous()
            else:
                for index, out in enumerate(split.outputs):
                    result[out] = tensor[index].contiguous()

        return result

    def update_config(
        self, config: QuantizationConfig | None
    ) -> QuantizationConfig | None:
        # weights are only regrouped, so the scheme is preserved; but entries
        # naming the packed expert module expand to their per-expert modules
        # (e.g. `...mlp.experts` -> `...mlp.experts.0.gate_proj`, ...), and
        # entries naming a packed projection have each expert index inserted
        # (e.g. `...mlp.experts.gate_up_proj` -> `...mlp.experts.0.gate_proj`)
        if config is not None:
            if config.ignore:
                config.ignore = _linearize_entries(
                    config.ignore,
                    self._module_outputs,
                    self.num_experts,
                    self.split_gate_up,
                )
            for scheme in config.config_groups.values():
                targets = getattr(scheme, "targets", None)
                if isinstance(targets, list):
                    scheme.targets = _linearize_entries(
                        targets,
                        self._module_outputs,
                        self.num_experts,
                        self.split_gate_up,
                    )
        return config

    def get_dependencies(self, weight_name: str) -> set[str]:
        # each packed tensor splits on its own, so no partner tensors are
        # needed and every tensor can be processed independently
        return set()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def build_split_tensors(
    packed_names: list[str], num_experts: int, split_gate_up: bool
) -> list[SplitTensor]:
    """
    Turn packed tensor names into :class:`SplitTensor` plans. For each name,
    the expert module segment is located and ``num_experts`` indexed output
    names are generated; with ``split_gate_up``, each ``gate_up_proj``
    segment is additionally renamed to a (gate, up) pair.
    """
    splits: list[SplitTensor] = []
    for name in packed_names:
        parts = name.split(".")
        pos = find_expert_module(parts)
        if pos is None:
            raise ValueError(
                f"Expert tensor {name} matched expert_pattern but no "
                "'expert'-containing module segment (e.g. experts) could be "
                "found to insert the expert index after"
            )
        module = ".".join(parts[: pos + 1])

        outputs: list[str] = []
        fused_gate_up = False
        for index in range(num_experts):
            indexed = ".".join(parts[: pos + 1] + [str(index)] + parts[pos + 1 :])
            if split_gate_up:
                gate = replace_segment(indexed, GATE_UP_PROJ, GATE_PROJ)
                if gate is not None:
                    fused_gate_up = True
                    outputs.extend(
                        [gate, replace_segment(indexed, GATE_UP_PROJ, UP_PROJ)]
                    )
                    continue
            outputs.append(indexed)
        splits.append(SplitTensor(name, module, num_experts, outputs, fused_gate_up))
    return splits


def build_module_outputs(splits: list[SplitTensor]) -> dict[str, list[str]]:
    """
    Map each expert module path to its per-expert (linearized) module names,
    ordered by expert index, with a trailing parameter segment
    (``weight_packed``, ``weight_scale``, ...) stripped. Used to rewrite
    config entries naming packed modules::

        model.layers.0.mlp.experts -> [
            model.layers.0.mlp.experts.0.gate_proj, ...,
            model.layers.0.mlp.experts.0.up_proj, ...,
            model.layers.0.mlp.experts.0.down_proj, ...,
        ]
    """
    splits_by_module: dict[str, list[SplitTensor]] = {}
    for split in splits:
        splits_by_module.setdefault(split.module, []).append(split)

    module_outputs: dict[str, list[str]] = {}
    for module, module_splits in splits_by_module.items():
        # output names each split contributes per expert (two when fused)
        widths = [2 if split.fused_gate_up else 1 for split in module_splits]
        entries: list[str] = []
        for index in range(module_splits[0].num_experts):
            for split, width in zip(module_splits, widths):
                start = width * index
                for out in split.outputs[start : start + width]:
                    entry = _module_entry(out, split)
                    if entry not in entries:
                        entries.append(entry)
        module_outputs[module] = entries
    return module_outputs


def _module_entry(out: str, split: SplitTensor) -> str:
    """Strip a trailing parameter segment from a linearized tensor name."""
    rest = split.name.split(".")[len(split.module.split(".")) :]
    # a lone trailing segment names the projection itself (some checkpoints
    # omit the parameter suffix); anything deeper ends in a parameter name,
    # which config entries do not include
    drop = len(rest[-1]) + 1 if len(rest) > 1 else 0
    return out[: len(out) - drop] if drop else out


def _linearize_entries(
    entries: list[str],
    module_outputs: dict[str, list[str]],
    num_experts: int,
    split_gate_up: bool,
) -> list[str]:
    """Rewrite each config entry to its linearized equivalents, deduplicated."""
    return list(
        dict.fromkeys(
            entry
            for source in entries
            for entry in _linearize_entry(
                source, module_outputs, num_experts, split_gate_up
            )
        )
    )


def _linearize_entry(
    entry: str,
    module_outputs: dict[str, list[str]],
    num_experts: int,
    split_gate_up: bool,
) -> list[str]:
    """
    Rewrite one packed config entry to its per-expert (linearized)
    equivalents. Regex (``re:``) and non-expert entries pass through
    unchanged. An entry naming a packed expert module exactly (e.g.
    ``...mlp.experts``) expands to that module's per-expert names; an entry
    naming a packed projection or deeper (e.g. ``...mlp.experts.gate_up_proj``)
    has each expert index inserted after the module segment.
    """
    if entry.startswith("re:"):
        return [entry]
    if entry in module_outputs:
        return list(module_outputs[entry])
    for module in module_outputs:
        if entry.startswith(module + "."):
            parts = entry.split(".")
            pos = len(module.split("."))
            expanded: list[str] = []
            for index in range(num_experts):
                indexed = ".".join(parts[:pos] + [str(index)] + parts[pos:])
                if split_gate_up:
                    gate = replace_segment(indexed, GATE_UP_PROJ, GATE_PROJ)
                    if gate is not None:
                        expanded.extend(
                            [gate, replace_segment(indexed, GATE_UP_PROJ, UP_PROJ)]
                        )
                        continue
                expanded.append(indexed)
            return expanded
    return [entry]


def _read_num_experts(
    packed_names: list[str],
    weight_map: dict[str, str],
    model_files: dict[str, str],
    split_gate_up: bool,
) -> int:
    """
    Read dim 0 of every packed expert tensor (without loading data) and
    return the shared expert count, validating the tensors are splittable.
    """
    shapes: dict[str, list[int]] = {}
    by_file: dict[str, list[str]] = {}
    for name in packed_names:
        by_file.setdefault(model_files[weight_map[name]], []).append(name)

    for path, names in by_file.items():
        with safe_open(path, framework="pt") as file:
            for name in names:
                shapes[name] = file.get_slice(name).get_shape()

    counts = {shape[0] for shape in shapes.values()}
    if len(counts) > 1:
        raise ValueError(
            f"Packed expert tensors disagree on the expert count (dim 0): "
            f"{sorted(counts)}. The expert_pattern may be matching tensors "
            "that are not stacked over experts."
        )
    num_experts = counts.pop()
    if num_experts <= 0:
        raise ValueError(
            f"Packed expert tensors hold {num_experts} experts; nothing to split"
        )

    if split_gate_up:
        for name, shape in shapes.items():
            if replace_segment(name, GATE_UP_PROJ, GATE_PROJ) is None:
                continue
            if len(shape) < 2 or shape[1] % 2 != 0:
                raise ValueError(
                    f"Fused expert tensor {name} has shape {shape}; expected a "
                    "[num_experts, 2*out, ...] layout to split gate_up_proj "
                    "into gate_proj + up_proj. Pass split_gate_up=False to "
                    "keep gate_up_proj fused."
                )
    return num_experts
