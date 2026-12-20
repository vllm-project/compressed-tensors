# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Model-level entry points built on `TensorStore`:

* `from_offloaded_model`: adopt a model which was dispatched with the existing
  `OffloadCache` implementation (or loaded with accelerate), without copying
* `dispatch_for_inference`: onload modules around their forward calls, replacing the
  forward wrapper installed by `offload_module`. Hooks do not replace `forward`, so
  forward patching and kernel swaps keep working.
"""

from __future__ import annotations

import contextlib

import torch
from compressed_tensors.offload.store.backends import (
    CPUBackend,
    DeviceBackend,
    DiskBackend,
)
from compressed_tensors.offload.store.homes import Checkpoint, Stored
from compressed_tensors.offload.store.store import (
    TensorStore,
    _direct_tensors,
    attach_store,
)
from compressed_tensors.offload.utils import send_tensors
from torch.nn import Module


__all__ = ["from_offloaded_model", "dispatch_for_inference", "remove_inference_hooks"]


def from_offloaded_model(
    model: Module, default_backend=None, offload_dir: str | None = None
) -> TensorStore:
    """
    Create a store for `model` and attach it. Modules offloaded with `OffloadCache`
    are converted without copying: cpu tensors become cpu-backed homes and
    disk-offloaded tensors become checkpoint homes which point at the existing files.
    All other real tensors are adopted into `default_backend`.

    :param model: model to adopt
    :param default_backend: backend for new tensors. Defaults to cpu, or disk if
        `offload_dir` is provided
    :param offload_dir: directory for disk-offloaded tensors
    :return: store attached to the model
    """
    from compressed_tensors.offload.cache import DiskCache, OffloadCache
    from compressed_tensors.offload.module import remove_module_offload

    if default_backend is None:
        default_backend = DiskBackend(offload_dir) if offload_dir else CPUBackend()
    store = attach_store(model, TensorStore(default_backend))
    backends = {"cpu": CPUBackend()}

    for module in model.modules():
        if not isinstance(module._parameters, OffloadCache):
            continue
        offload_device = module._parameters.offload_device
        remove_module_offload(module, onload_tensors=False)

        for name, tensor in _direct_tensors(module).items():
            if offload_device == "disk":
                info = DiskCache.index[tensor]
                home = Checkpoint(
                    shape=tensor.shape,
                    dtype=tensor.dtype,
                    file=info["safetensors_file"],
                    key=info["weight_name"],
                )
            else:
                key = str(offload_device)
                backend = backends.setdefault(
                    key,
                    CPUBackend() if key == "cpu" else DeviceBackend(offload_device),
                )
                home = Stored(
                    shape=tensor.shape,
                    dtype=tensor.dtype,
                    backend=backend,
                    handle=tensor,
                )
            store.register(module, name, home)

    store.adopt(model)  # any remaining real tensors
    return store


def dispatch_for_inference(
    model: Module, store: TensorStore, device: torch.device | str
) -> Module:
    """
    Onload each leaf module around its forward call, and move its inputs to `device`

    :param model: model whose store is used to onload modules
    :param store: store attached to the model
    :param device: execution device
    """
    for module in model.modules():
        if not store.homes(module):
            continue

        def pre_hook(module, args, kwargs, _device=torch.device(device)):
            stack = contextlib.ExitStack()
            stack.enter_context(store.onload([module], _device))
            module._ct_onload_stack = stack
            return send_tensors(args, device=_device), send_tensors(
                kwargs, device=_device
            )

        def post_hook(module, args, output):
            module._ct_onload_stack.close()
            del module._ct_onload_stack
            return output

        module._ct_inference_hooks = (
            module.register_forward_pre_hook(pre_hook, with_kwargs=True),
            module.register_forward_hook(post_hook),
        )

    return model


def remove_inference_hooks(model: Module) -> Module:
    for module in model.modules():
        for handle in getattr(module, "_ct_inference_hooks", ()):
            handle.remove()
        module.__dict__.pop("_ct_inference_hooks", None)
    return model
