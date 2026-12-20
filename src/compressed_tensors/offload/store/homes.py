# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
A `Home` describes how to produce the value of one tensor slot of a model.

Every parameter and buffer slot that is not resident on its execution device is
backed by exactly one home. Homes form a small DAG: stored and checkpoint homes are
leaves, while derived homes compute their value from other homes. Resolving a home
during an onload scope is memoized, so homes shared by several slots (tied weights,
or a fused tensor which several linearized experts are sliced from) are only
materialized once per scope.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch


if TYPE_CHECKING:
    from compressed_tensors.offload.store.backends import Backend


__all__ = [
    "leaves",
    "Home",
    "Stored",
    "Checkpoint",
    "Init",
    "Derived",
    "DerivedOutput",
    "Memo",
]

# home -> materialized tensor, shared across one onload scope
Memo = dict["Home", Any]


@dataclass(eq=False)
class Home(ABC):
    """
    Describes how to produce the value of a tensor. Homes are compared by identity,
    two slots which share a home share a tensor.

    :param shape: shape of the produced tensor
    :param dtype: dtype of the produced tensor
    """

    shape: torch.Size
    dtype: torch.dtype

    def resolve(self, device: torch.device | str, memo: Memo) -> torch.Tensor:
        """
        Produce this home's value on `device`, reusing any value already produced
        within the same onload scope

        :param device: device to produce the tensor on
        :param memo: per-scope cache of produced values
        :return: tensor value of this home
        """
        if self not in memo:
            memo[self] = self._materialize(device, memo)
        return memo[self]

    @abstractmethod
    def _materialize(self, device: torch.device | str, memo: Memo) -> torch.Tensor:
        raise NotImplementedError()

    @property
    def nbytes(self) -> int:
        """Bytes this home occupies once materialized, used for memory planning"""
        return self.shape.numel() * self.dtype.itemsize

    def meta(self, parameter: bool = False) -> torch.Tensor:
        """Meta placeholder used in the module while this home is not resident"""
        empty = torch.empty(self.shape, dtype=self.dtype, device="meta")
        return torch.nn.Parameter(empty, requires_grad=False) if parameter else empty


@dataclass(eq=False)
class Stored(Home):
    """
    A tensor held by a storage backend (cpu, shared cpu, disk, or device)

    :param backend: backend which owns the stored data
    :param handle: backend-specific handle to the stored data
    """

    backend: "Backend" = field(kw_only=True)
    handle: Any = field(kw_only=True)
    # handle produced by `TensorStore.prefetch`, consumed by the next load
    staged: Any = field(default=None, kw_only=True, repr=False)

    def _materialize(self, device: torch.device | str, memo: Memo) -> torch.Tensor:
        handle = self.handle if self.staged is None else self.staged
        self.staged = None
        return self.backend.load(handle, device)

    def stage(self, pin_memory: bool = False):
        """Stage this tensor for a fast later onload (see `Backend.stage`)"""
        if self.staged is None:
            self.staged = self.backend.stage(self.handle, pin_memory=pin_memory)

    def write(self, tensor: torch.Tensor) -> "Stored":
        """
        Write a new value into this home. Values with the same shape and dtype are
        updated in place, otherwise a new stored home is returned

        :param tensor: new value
        :return: home which holds the new value
        """
        if tensor.shape == self.shape and tensor.dtype == self.dtype:
            self.backend.update(self.handle, tensor)
            return self
        return self.backend.store(tensor)


@dataclass(eq=False)
class Checkpoint(Home):
    """
    A tensor read directly from a safetensors checkpoint file, optionally sliced.
    Allows models to be initialized on meta and onloaded straight from the
    checkpoint, without first loading through accelerate.

    :param file: path to the safetensors file
    :param key: tensor key within the file
    :param index: optional slice of the tensor to read
    """

    file: str = field(kw_only=True)
    key: str = field(kw_only=True)
    index: tuple[slice | int, ...] | None = field(default=None, kw_only=True)

    def _materialize(self, device: torch.device | str, memo: Memo) -> torch.Tensor:
        from safetensors import safe_open

        with safe_open(self.file, framework="pt", device=str(device)) as file:
            if self.index is None:
                return file.get_tensor(self.key)
            return file.get_slice(self.key)[self.index]


@dataclass(eq=False)
class Init(Home):
    """
    A tensor which has not been written yet, and is initialized on first onload.
    Used for parameters created while the model is on meta, such as qparams.

    :param fill: value used to initialize the tensor
    """

    fill: float = field(default=0.0, kw_only=True)

    def _materialize(self, device: torch.device | str, memo: Memo) -> torch.Tensor:
        return torch.full(self.shape, self.fill, dtype=self.dtype, device=device)


@dataclass(eq=False)
class Derived(Home):
    """
    A group of tensors computed from other homes. Used by restructures, such as
    decompression, MoE linearization, or norm offset conversion, to describe the
    restructured model's tensors in terms of the original model's tensors.

    A single derivation may produce several outputs (for example, one fused experts
    tensor produces a gate and up projection for every expert). Each output slot is
    backed by a `DerivedOutput` which indexes into this group, so the derivation
    function runs once per onload scope.

    :param fn: function mapping input tensors to a dict of output tensors
    :param inputs: homes whose values are passed to `fn`, in order
    """

    fn: Callable[..., dict[str, torch.Tensor]] = field(kw_only=True)
    inputs: Sequence[Home] = field(kw_only=True)

    def _materialize(self, device: torch.device | str, memo: Memo) -> torch.Tensor:
        raise TypeError("Derived groups are resolved through `DerivedOutput`")

    def resolve_group(
        self, device: torch.device | str, memo: Memo
    ) -> dict[str, torch.Tensor]:
        if self not in memo:
            inputs = [home.resolve(device, memo) for home in self.inputs]
            memo[self] = self.fn(*inputs)
        return memo[self]

    def output(
        self, name: str, shape: torch.Size, dtype: torch.dtype
    ) -> "DerivedOutput":
        """Create the home of one output of this derivation"""
        return DerivedOutput(shape=shape, dtype=dtype, group=self, name=name)


@dataclass(eq=False)
class DerivedOutput(Home):
    """
    One named output of a `Derived` group

    :param group: derivation which produces this output
    :param name: name of this output within the group's outputs
    """

    group: Derived = field(kw_only=True)
    name: str = field(kw_only=True)

    def _materialize(self, device: torch.device | str, memo: Memo) -> torch.Tensor:
        return self.group.resolve_group(device, memo)[self.name]


def leaves(home: Home) -> list[Home]:
    """Return the stored, checkpoint, and init homes which `home` is computed from"""
    match home:
        case DerivedOutput():
            return leaves(home.group)
        case Derived():
            return [leaf for input in home.inputs for leaf in leaves(input)]
        case _:
            return [home]
