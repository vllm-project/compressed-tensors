# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
`TensorStore`: one model, explicit residency.

The model is a single, ordinary module tree. A slot (a parameter or buffer of a
module) is either *resident*, holding a real tensor on its execution device, or
*offloaded*, holding a meta placeholder whose value is described by a `Home`.

All movement happens through one primitive, `TensorStore.onload`:

```python
with store.onload(modules, device):
    ...  # modules hold real tensors on `device`; use plain torch
# on exit: finalizers run, every slot is written back to its home, slots are meta
```

There are no wrapped forwards, no cache objects in `module._parameters`, no global
flags, and no shadow copies of modules.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from weakref import WeakKeyDictionary

import torch
from compressed_tensors.offload.store.backends import Backend, CPUBackend
from compressed_tensors.offload.store.homes import (
    Derived,
    DerivedOutput,
    Home,
    Memo,
    Stored,
    leaves,
)
from torch.nn import Module, Parameter


__all__ = ["TensorStore", "MissingHomeError", "attach_store", "get_store"]

_STORE_ATTR = "_ct_tensor_store"

# called on scope exit, before writeback; may return a module which replaces `module`
Finalizer = Callable[[Module], Module | None]


class MissingHomeError(RuntimeError):
    """Raised when onloading a meta slot which no home describes"""


class TensorStore:
    """
    Tracks the home of every offloaded slot of a model and moves tensors between
    homes and execution devices.

    :param default_backend: backend used for tensors which do not yet have a home,
        such as tensors created or replaced while modules are onloaded
    """

    def __init__(self, default_backend: Backend | None = None):
        self.default_backend = default_backend or CPUBackend()
        self._homes: WeakKeyDictionary[Module, dict[str, Home]] = WeakKeyDictionary()
        self._finalizers: WeakKeyDictionary[Module, list[Finalizer]] = (
            WeakKeyDictionary()
        )
        self._resident: WeakKeyDictionary[Module, torch.device] = WeakKeyDictionary()

        # a single worker preserves staging order and bounds staged memory
        self._stage_executor = ThreadPoolExecutor(max_workers=1)
        self._pending_stage: Future | None = None

    # ------------------------------------------------------------------ #
    # Registration
    # ------------------------------------------------------------------ #

    def register(self, module: Module, name: str, home: Home):
        """
        Back a slot of `module` with `home`, leaving a meta placeholder in the slot

        :param module: module which owns the slot
        :param name: name of the parameter or buffer
        :param home: home which describes the slot's value
        """
        self._homes.setdefault(module, {})[name] = home
        _set_slot(module, name, home.meta(parameter=name in module._parameters))

    def adopt(
        self, module: Module, backend: Backend | None = None, recurse: bool = True
    ):
        """
        Move every real tensor of `module` into storage, replacing it with a meta
        placeholder. Shared tensors (such as tied weights) share one home.

        :param module: module whose tensors to adopt
        :param backend: backend to store tensors with. Defaults to `default_backend`
        :param recurse: whether to adopt the tensors of submodules
        """
        backend = backend or self.default_backend

        # collect slots first: registering a slot of a tied tensor replaces it
        slots = [
            (submodule, name, tensor)
            for submodule in (module.modules() if recurse else (module,))
            for name, tensor in _direct_tensors(submodule).items()
            if not tensor.is_meta
        ]

        shared: dict[int, Home] = {}
        for submodule, name, tensor in slots:
            key = id(tensor)
            if key not in shared:
                shared[key] = backend.store(tensor)
            self.register(submodule, name, shared[key])

    def unregister(self, module: Module, name: str):
        """Forget the home of a slot, for example after a restructure removes it"""
        self._homes.get(module, {}).pop(name, None)

    def derive(
        self,
        fn: Callable[..., dict[str, torch.Tensor]],
        inputs: Sequence[Home],
        outputs: dict[str, tuple[Module, str]],
    ) -> Derived:
        """
        Describe slots of a (restructured) module as a function of existing homes.
        The function runs at most once per onload scope, on onloaded inputs.

        :param fn: maps onloaded input tensors to a dict of output tensors
        :param inputs: homes passed to `fn`, in order
        :param outputs: maps each key returned by `fn` to the slot it fills. Slot
            shapes and dtypes are read from the slots' current meta tensors
        :return: the derivation, which can be used as an input to other derivations
        """
        group = Derived(
            shape=torch.Size([0]), dtype=torch.uint8, fn=fn, inputs=list(inputs)
        )
        for key, (module, name) in outputs.items():
            placeholder = getattr(module, name)
            self.register(
                module, name, group.output(key, placeholder.shape, placeholder.dtype)
            )
        return group

    def add_finalizer(self, module: Module, finalizer: Finalizer):
        """
        Run `finalizer` when `module` leaves an onload scope, before writeback. Used
        by temporary restructures to restore the original module. Finalizers run once.
        """
        self._finalizers.setdefault(module, []).append(finalizer)

    def home(self, module: Module, name: str) -> Home | None:
        return self._homes.get(module, {}).get(name)

    def homes(self, module: Module) -> dict[str, Home]:
        return dict(self._homes.get(module, {}))

    def nbytes(self, modules: Iterable[Module]) -> int:
        """Bytes needed to onload `modules`, used for memory planning"""
        return sum(
            home.nbytes for module in modules for home in self.homes(module).values()
        )

    def derivation_groups(self, modules: Iterable[Module]) -> list[list[Module]]:
        """
        Partition `modules` so that modules whose tensors come from the same
        derivation (for example, all experts of a linearized experts block) are in
        the same partition. Onloading each partition in one scope runs each
        derivation once.

        :param modules: modules to partition, in order
        :return: partitions, ordered by their first module
        """
        partitions: dict[Module | Derived, list[Module]] = {}
        for module in modules:
            groups = {
                home.group
                for home in self.homes(module).values()
                if isinstance(home, DerivedOutput)
            }
            # TODO: merge partitions when a module draws from several derivations
            key = next(iter(groups), module)
            partitions.setdefault(key, []).append(module)
        return list(partitions.values())

    def is_resident(self, module: Module) -> bool:
        return module in self._resident

    def device_of(self, module: Module) -> torch.device | None:
        """Execution device of a resident module, otherwise None"""
        return self._resident.get(module)

    # ------------------------------------------------------------------ #
    # Movement
    # ------------------------------------------------------------------ #

    def prefetch(self, modules: Iterable[Module], pin_memory: bool = False) -> Future:
        """
        Asynchronously stage the stored tensors of `modules` (for example, read
        disk tensors into pinned cpu memory) so that a later `onload` is faster
        """
        modules = list(modules)

        def stage():
            for module in modules:
                for home in self.homes(module).values():
                    for leaf in leaves(home):
                        if isinstance(leaf, Stored):
                            leaf.stage(pin_memory=pin_memory)

        self._pending_stage = self._stage_executor.submit(stage)
        return self._pending_stage

    @contextlib.contextmanager
    def onload(
        self,
        modules: Iterable[Module],
        device: torch.device | str,
        finalize: bool = True,
    ) -> Iterator[list[Module]]:
        """
        Make the direct tensors of `modules` resident on `device` for the duration of
        the context. Within the context, modules are ordinary torch modules: read,
        assign, replace, or delete tensors freely.

        On exit:
        1. finalizers registered for these modules run (e.g. restoring temporary
           restructures), which may replace modules
        2. every real tensor in a slot is written back to its home. Tensors without
           a home, or whose home cannot be written (derived, init, checkpoint), are
           stored with `default_backend`
        3. slots are replaced with meta placeholders

        :param modules: modules to onload. Submodules are not included implicitly
        :param device: execution device
        :param finalize: whether to run finalizers on exit. Pass False to keep
            temporary restructures applied for a later scope
        :return: the onloaded modules
        """
        if self._pending_stage is not None:
            self._pending_stage.result()
            self._pending_stage = None

        modules = [m for m in dict.fromkeys(modules) if m not in self._resident]
        device = torch.device(device)
        memo: Memo = {}

        with torch.no_grad():
            for module in modules:
                for name, home in self.homes(module).items():
                    _set_slot(module, name, home.resolve(device, memo))
                self._check_complete(module)
                self._resident[module] = device

        try:
            yield modules
        finally:
            memo.clear()
            with torch.no_grad():
                for module in modules:
                    if finalize:
                        module = self._finalize(module)
                    self._offload(module)

    def _finalize(self, module: Module) -> Module:
        for finalizer in self._finalizers.pop(module, []):
            replacement = finalizer(module)
            if isinstance(replacement, Module) and replacement is not module:
                self._resident.pop(module, None)
                self._homes.pop(module, None)
                module = replacement
        return module

    def _offload(self, module: Module):
        homes = self._homes.setdefault(module, {})
        written: dict[int, Home] = {}
        tensors = _direct_tensors(module)

        # drop homes of slots which were deleted, e.g. by compression
        for name in set(homes) - set(tensors):
            del homes[name]

        for name, tensor in tensors.items():
            if tensor.is_meta:
                continue
            key = id(tensor)
            if key not in written:
                home = homes.get(name)
                if isinstance(home, Stored):
                    written[key] = home.write(tensor)
                else:
                    written[key] = self.default_backend.store(tensor)
            self.register(module, name, written[key])

        self._resident.pop(module, None)

    def _check_complete(self, module: Module):
        for name, tensor in _direct_tensors(module).items():
            if tensor.is_meta:
                raise MissingHomeError(
                    f"{type(module).__name__}.{name} is on meta, but no home describes "
                    "its value. Register one with `TensorStore.register`, for example "
                    "an `Init` home for parameters created on meta"
                )


def attach_store(model: Module, store: TensorStore) -> TensorStore:
    """Attach `store` to `model`, so that it can be retrieved with `get_store`"""
    object.__setattr__(model, _STORE_ATTR, store)
    return store


def get_store(model: Module) -> TensorStore | None:
    """Get the store attached to `model`, if any"""
    return getattr(model, _STORE_ATTR, None)


def _direct_tensors(module: Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor
        for name, tensor in (*module._parameters.items(), *module._buffers.items())
        if tensor is not None
    }


def _set_slot(module: Module, name: str, tensor: torch.Tensor):
    """
    Place `tensor` in a slot. Existing `Parameter` objects keep their identity, so
    references held by hooks, observers, and optimizers remain valid.
    """
    if name in module._parameters:
        current = module._parameters[name]
        value = Parameter(tensor, requires_grad=current.requires_grad)
        value.__dict__ = current.__dict__.copy()  # keep custom attributes
        try:
            torch.utils.swap_tensors(current, value)
        except RuntimeError:
            # swapping fails if the parameter has weak references; replace instead
            module._parameters[name] = value
    else:
        module._buffers[name] = tensor
