# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Storage backends own the bytes of offloaded tensors. They replace the matrix of
`OffloadCache` subclasses ({CPU, Device, Disk} x {local, distributed}): whether
storage is shared across ranks is a property of the backend, not a separate class.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
from compressed_tensors.offload.store.homes import Stored


__all__ = ["Backend", "CPUBackend", "DeviceBackend", "DiskBackend"]


class Backend(ABC):
    """
    Owns the storage of offloaded tensors and moves them to and from devices
    """

    def store(self, tensor: torch.Tensor) -> Stored:
        """
        Store a tensor and return the home which refers to it

        :param tensor: tensor on any device
        :return: stored home of the tensor
        """
        return Stored(
            shape=tensor.shape,
            dtype=tensor.dtype,
            backend=self,
            handle=self.put(tensor),
        )

    @abstractmethod
    def put(self, tensor: torch.Tensor) -> Any:
        """Write a new tensor into storage, returning its handle"""
        raise NotImplementedError()

    @abstractmethod
    def load(self, handle: Any, device: torch.device | str) -> torch.Tensor:
        """Read a stored tensor onto `device`"""
        raise NotImplementedError()

    @abstractmethod
    def update(self, handle: Any, tensor: torch.Tensor) -> None:
        """Overwrite a stored tensor with new data of the same shape and dtype"""
        raise NotImplementedError()

    def stage(self, handle: Any, pin_memory: bool = False) -> Any:
        """
        Prepare a stored tensor for a fast later `load`, for example by reading it
        from disk into (pinned) cpu memory. Returns the staged handle.
        """
        return handle

    def free(self, handle: Any) -> None:
        """Release storage which is no longer referenced by any home"""


class CPUBackend(Backend):
    """
    Stores tensors in cpu memory. When `shared`, tensors are placed in shared memory
    so that all ranks of a distributed job can map the same storage.
    """

    def __init__(self, shared: bool = False):
        self.shared = shared

    def put(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.detach().to("cpu", copy=True)
        if self.shared:
            # TODO: exchange shared memory handles across ranks, as is done by
            # `cache.dist_batch.batch_offload_sync` today
            tensor.share_memory_()
        return tensor

    def load(self, handle: torch.Tensor, device: torch.device | str) -> torch.Tensor:
        return handle.to(device, non_blocking=handle.is_pinned())

    def update(self, handle: torch.Tensor, tensor: torch.Tensor) -> None:
        with torch.no_grad():
            handle.copy_(tensor)

    def stage(self, handle: torch.Tensor, pin_memory: bool = False) -> torch.Tensor:
        return handle.pin_memory() if pin_memory and not handle.is_pinned() else handle


class DeviceBackend(Backend):
    """
    Keeps tensors on an accelerator. Used for modules which are pinned to a device,
    such as when a model fits entirely on device or is dispatched across devices.
    """

    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)

    def put(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().to(self.device)

    def load(self, handle: torch.Tensor, device: torch.device | str) -> torch.Tensor:
        return handle.to(device)

    def update(self, handle: torch.Tensor, tensor: torch.Tensor) -> None:
        with torch.no_grad():
            handle.copy_(tensor)


class DiskBackend(Backend):
    """
    Stores tensors as safetensors files within `offload_dir`
    """

    def __init__(self, offload_dir: str | os.PathLike):
        self.offload_dir = Path(offload_dir).resolve()
        self.offload_dir.mkdir(parents=True, exist_ok=True)

    def put(self, tensor: torch.Tensor) -> Path:
        from safetensors.torch import save_file

        path = self.offload_dir / f"ct_store_{uuid4().hex}.safetensors"
        save_file({"tensor": tensor.detach().contiguous().cpu()}, str(path))
        return path

    def load(self, handle: Path | torch.Tensor, device: torch.device | str):
        if isinstance(handle, torch.Tensor):  # staged
            return handle.to(device, non_blocking=handle.is_pinned())

        from safetensors import safe_open

        with safe_open(str(handle), framework="pt", device=str(device)) as file:
            return file.get_tensor("tensor")

    def update(self, handle: Path, tensor: torch.Tensor) -> None:
        from safetensors.torch import save_file

        save_file({"tensor": tensor.detach().contiguous().cpu()}, str(handle))

    def stage(self, handle: Path, pin_memory: bool = False) -> torch.Tensor:
        tensor = self.load(handle, "cpu")
        return tensor.pin_memory() if pin_memory else tensor

    def free(self, handle: Path) -> None:
        Path(handle).unlink(missing_ok=True)
