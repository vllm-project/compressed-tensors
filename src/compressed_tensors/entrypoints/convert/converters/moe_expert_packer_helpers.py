# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from compressed_tensors.utils.consolidate import consolidate_module_names
from compressed_tensors.utils.moe import find_expert_index
from safetensors import safe_open


__all__ = [
    "OutputTensor",
    "build_output_tensors",
    "pack_weight_shape",
    "replace_segment",
    "repack_ignore",
    "repack_target",
    "validate_linearized",
]

GATE_PROJ = "gate_proj"
UP_PROJ = "up_proj"
GATE_UP_PROJ = "gate_up_proj"


@dataclass
class OutputTensor:
    """
    A single stacked output tensor and the per-expert source tensors it is built
    from. ``sources`` holds one ordered (by expert index) member list per source
    projection: one list for a plain stack, two (gate, up) for a fused output.
    """

    name: str
    sources: list[list[str]]

    @property
    def anchor(self) -> str:
        # the lowest-index tensor of the first projection; the output's primary
        # weight, whose shard the packed result is written to
        return self.sources[0][0]

    @property
    def members(self) -> list[str]:
        return [name for group in self.sources for name in group]


def replace_segment(name: str, old: str, new: str) -> str | None:
    """Replace the first dot-segment equal to ``old`` with ``new``, or None."""
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part == old:
            parts[i] = new
            return ".".join(parts)
    return None


def build_output_tensors(
    groups: dict[str, list[str]], fuse_gate_up: bool
) -> list[OutputTensor]:
    """
    Turn the per-projection groups into output tensors. With ``fuse_gate_up``,
    each ``gate_proj`` group is paired with its ``up_proj`` sibling into a single
    ``gate_up_proj`` output; all other groups stack on their own.
    """
    up_of_gate: dict[str, str] = {}
    if fuse_gate_up:
        for name in groups:
            up_name = replace_segment(name, GATE_PROJ, UP_PROJ)
            if up_name in groups:
                up_of_gate[name] = up_name
    fused_up = set(up_of_gate.values())

    output_tensors: list[OutputTensor] = []
    for name, members in groups.items():
        if name in fused_up:
            continue  # emitted as part of its gate partner
        if name in up_of_gate:
            up_members = groups[up_of_gate[name]]
            if len(members) != len(up_members):
                raise ValueError(
                    f"Cannot fuse {name!r} ({len(members)} experts) with "
                    f"{up_of_gate[name]!r} ({len(up_members)} experts)"
                )
            fused_name = replace_segment(name, GATE_PROJ, GATE_UP_PROJ)
            output_tensors.append(OutputTensor(fused_name, [members, up_members]))
        else:
            output_tensors.append(OutputTensor(name, [members]))
    return output_tensors


def repack_ignore(ignore: list[str]) -> list[str]:
    """
    Rewrite each per-expert-module ignore entry to its packed name, dropping the
    expert-index segment and everything after it, and deduplicating the result
    (an expert's gate/up/down projections all collapse to the same module).
    Regex (``re:``) and non-expert entries pass through unchanged.
    """
    result: list[str] = []
    for entry in ignore:
        if not entry.startswith("re:"):
            found = find_expert_index(entry.split("."))
            if found is not None:
                entry = ".".join(entry.split(".")[: found[0]])
        if entry not in result:
            result.append(entry)
    return result


def repack_target(
    target: str,
    fuse_gate_up: bool,
    pack_module: dict[str, str] | None = None,
    all_modules: list[str] | None = None,
) -> list[str]:
    """
    Rewrite a per-expert-module target to its packed name(s).

    Exact targets drop the expert-index segment and, when fusing, map
    ``gate_proj``/``up_proj`` to the fused ``gate_up_proj``; non-expert targets
    pass through unchanged. A single-element list is always returned for exact
    targets.

    Regex (``re:``) targets that match any of the per-expert modules being
    packed are rewritten: the matched expert modules are mapped to their packed
    module names and consolidated via :func:`consolidate_module_names` (a
    rectangle of numeric indexes, e.g. layer indices, collapses into a single
    anchored regex; anything else stays a literal or an alternation). Any
    other modules the regex matched are consolidated the same way and appended,
    so the rewritten config covers exactly the same non-expert modules as
    before. Regex targets that match no expert module pass through unchanged.
    When ``pack_module`` is not provided (e.g. manually constructed
    converters), regex targets always pass through unchanged. When
    ``all_modules`` is not provided, the original regex is kept alongside the
    new packed target, since the modules it may cover cannot be determined.
    """
    if target.startswith("re:"):
        if not pack_module:
            return [target]
        pattern = re.compile(target[len("re:") :])
        matched = [module for module in pack_module if pattern.match(module)]
        if not matched:
            return [target]
        packed = list(dict.fromkeys(pack_module[module] for module in matched))
        new_targets = consolidate_module_names(packed)
        if all_modules is not None:
            others = [
                module
                for module in all_modules
                if module not in pack_module and pattern.match(module)
            ]
            new_targets += consolidate_module_names(others)
        else:
            new_targets.append(target)
        return new_targets
    parts = target.split(".")
    found = find_expert_index(parts)
    if found is None:
        return [target]
    del parts[found[0]]
    if fuse_gate_up:
        for proj in (GATE_PROJ, UP_PROJ):
            replaced = replace_segment(".".join(parts), proj, GATE_UP_PROJ)
            if replaced is not None:
                return [replaced]
    return [".".join(parts)]


def validate_linearized(groups, weight_map, model_files):
    """Guard against experts that are already stacked (3D)."""
    anchor = next(iter(groups.values()))[0]
    with safe_open(model_files[weight_map[anchor]], framework="pt") as f:
        ndim = len(f.get_slice(anchor).get_shape())
    if ndim >= 3 and anchor.endswith("weight_packed"):
        raise ValueError(
            f"Expert tensor {anchor} is already {ndim}D; experts appear to be "
            "packed already, nothing to repack."
        )


def pack_weight_shape(
    output_tensor: OutputTensor, tensors: dict[str, torch.Tensor]
) -> torch.Tensor:
    """
    Build the 1D ``[num_experts, total_out, in_features]`` ``weight_shape`` tensor
    for a stacked (and optionally gate+up fused) pack-quantized expert weight.
    """
    first = tensors[output_tensor.anchor]
    if first.ndim != 1 or first.shape[0] != 2:
        raise ValueError(
            f"Cannot pack {output_tensor.name!r}: expected per-expert 2D "
            f"weight_shape of shape (2,), got {tuple(first.shape)} from "
            f"{output_tensor.anchor!r}"
        )
    if first.device.type == "meta":
        for member in output_tensor.members:
            t = tensors[member]
            if t.shape != (2,):
                raise ValueError(
                    f"Cannot pack {output_tensor.name!r}: expected per-expert "
                    f"weight_shape of shape (2,), got {tuple(t.shape)} from {member!r}"
                )
        return torch.empty((3,), dtype=first.dtype, device="meta")

    num_experts = len(output_tensor.sources[0])
    total_out = 0
    in_features: int | None = None
    for group in output_tensor.sources:
        ref = tensors[group[0]]
        if ref.shape != (2,):
            raise ValueError(
                f"Cannot pack {output_tensor.name!r}: expected per-expert "
                f"weight_shape of shape (2,), got {tuple(ref.shape)} from {group[0]!r}"
            )
        for member in group[1:]:
            cur = tensors[member]
            if cur.shape != (2,) or not torch.equal(cur, ref):
                raise ValueError(
                    f"Cannot pack {output_tensor.name!r}: expert weight_shape "
                    f"mismatch between {group[0]!r} ({ref.tolist()}) and "
                    f"{member!r} ({cur.tolist()})"
                )
        proj_out, proj_in = int(ref[0].item()), int(ref[1].item())
        if in_features is None:
            in_features = proj_in
        elif proj_in != in_features:
            raise ValueError(
                f"Cannot pack {output_tensor.name!r}: fused projections disagree "
                f"on in_features ({in_features} vs {proj_in} from {group[0]!r})"
            )
        total_out += proj_out

    assert in_features is not None
    return torch.tensor(
        [num_experts, total_out, in_features],
        dtype=first.dtype,
        device=first.device,
    )
