# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Optional
from uuid import uuid4

import torch
import torch.distributed as dist
from compressed_tensors.distributed import is_source_process
from compressed_tensors.logger import logger
from compressed_tensors.offload.cache.base import OffloadCache
from compressed_tensors.offload.cache.disk_utils import _evict
from compressed_tensors.offload.cache.utils import (
    catch_pinned_mem_error,
    load_disk_tensor_from_offload,
)
from compressed_tensors.offload.utils import send_tensors
from compressed_tensors.utils import is_accelerator_type
from safetensors.torch import save_file


if TYPE_CHECKING:
    from torch._prims_common import DeviceLikeType


class DiskCache(OffloadCache):
    """
    Handles offloading and onloading tensors from/to disk.

    Tensors usually start as a key in safetensors file, converted by (TODO NAME).
    New or updated tensors are written to new safetensors files in `offload_dir`.

    Tensors are stored in memory as meta tensors. The mapping between offloaded meta
    tensors and their locations on disk is defined by `index`.
    """

    offload_device = "disk"

    # offloaded tensors -> weight info
    index: dict[torch.Tensor, dict[str, str]] = dict()

    # directory where new tensors are written to
    offload_dir: str
    _ct_file_prefix = "ct_disk_cache"

    def __init__(
        self,
        onload_device: torch.device,
        offload_device: Optional["DeviceLikeType | Literal['disk']"] = None,
        offload_dir: Optional[str] = None,
    ):
        super().__init__(onload_device, offload_device=offload_device)
        if offload_device is not None:
            assert str(offload_device) == str(self.offload_device)

        if offload_dir is None:
            raise ValueError(
                "Must provide an `offload_dir` to perform disk offloading "
                "(add `offload_folder` argument to `from_pretrained`)"
            )
        # Resolve relative paths to absolute paths for symlink creation
        self.offload_dir = Path(offload_dir).resolve()

    @catch_pinned_mem_error
    def stage(
        self,
        offloaded: torch.Tensor | None,
        pin_memory: bool = False,
    ) -> torch.Tensor | None:
        """
        Stage a disk-backed tensor for a later onload.

        :param offloaded: meta tensor to stage
        :param pin_memory: whether to use page-locked CPU memory
        :return: staged tensor
        """
        if offloaded is None:
            return None

        weight_info = self.index[offloaded]

        return load_disk_tensor_from_offload(
            weight_info,
            device="cpu",
            template=offloaded,
            pin_memory=pin_memory and torch.device(self.onload_device).type != "cpu",
        )

    def onload(self, offloaded: torch.Tensor | None) -> torch.Tensor | None:
        """
        Onload a tensor from disk/meta to device

        :param offloaded: meta tensor to onload
        :return: device tensor, read from disk
        """
        if offloaded is None:
            return None

        device = _get_safe_open_device(self.onload_device)

        if self.is_staged:
            onloaded = send_tensors(offloaded, device=device, copy=False)
        else:
            weight_info = self.index[offloaded]
            onloaded = load_disk_tensor_from_offload(
                weight_info, device=device, template=offloaded
            )

        return onloaded

    def offload(
        self, tensor: torch.Tensor | None, offloaded: Optional[torch.Tensor] = None
    ) -> torch.Tensor | None:
        """
        Offload a tensor to disk by writing a new safetensors file

        :param tensor: tensor on any device
        :param offloaded: optional meta tensor used to look up an existing file
        :return: meta tensor representing the offloaded tensor
        """
        if tensor is None:
            return None

        if tensor.device.type == "meta":
            assert tensor in self.index
            return tensor

        if offloaded is None:
            offloaded = send_tensors(tensor, device="meta")

        if tensor.dtype != offloaded.dtype:
            logger.bind(log_once=True).warning(
                f"Dtype mismatch during offload: tensor dtype {tensor.dtype} "
                f"does not match offloaded meta tensor dtype {offloaded.dtype}"
            )

        file_path = self._get_ct_file_path(self.offload_dir, offloaded)
        self.index[offloaded] = {
            "safetensors_file": file_path,
            "weight_name": "weight",
            "dtype": str(tensor.dtype).removeprefix("torch."),
        }

        assert self._is_ct_file_path(file_path), f"Attempted to write to {file_path}"
        # safetensors requires contiguous tensors; compressed/packed weights (e.g.
        # NVFP4, FP8 block) may be non-contiguous views after compression.
        save_file({"weight": tensor.contiguous()}, file_path)
        return offloaded

    def __delitem__(self, key: str):
        """
        Remove the offload associated with `key`. If a new file was created to store
        updated tensor data, that new tensor data file is deleted.

        Any references to onloaded tensors held by this class are invalidated.

        :param key: name of tensor to invalidate
        """
        offloaded = self.offloaded_values[key]
        if not self.onloading_disabled:
            file_path = self.index[offloaded]["safetensors_file"]
            if self._is_ct_file_path(file_path):
                self._remove_file(file_path)
            del self.index[offloaded]
        super().__delitem__(key)

    def _remove_file(self, file_path: str) -> None:
        """Remove a cache-owned file when its last in-process reference is gone."""
        os.remove(file_path)

    def update_offload(self, offloaded: torch.Tensor, data: torch.Tensor | None):
        """
        Write new param data to file that already exists.

        :param offloaded: meta tensors representating parameter to update
        :param data: new data
        """
        # get weight info from index
        assert offloaded in self.index, "Cannot find offload to update"
        weight_info = self.index[offloaded]
        file_path = weight_info["safetensors_file"]
        weight_name = weight_info["weight_name"]
        dtype = getattr(torch, weight_info["dtype"])

        assert self._is_ct_file_path(file_path), f"Attempted to write to {file_path}"

        # Replacing the path atomically handles checkpoint symlinks without an unlink
        # gap. Evict a cached handle to regular files so later reads see new contents.
        if not os.path.islink(file_path):
            _evict(file_path)

        temporary_path = f"{file_path}.tmp-{os.getpid()}-{id(offloaded)}"
        try:
            save_file(
                {weight_name: data.reshape_as(offloaded).to(dtype=dtype)},
                temporary_path,
            )
            os.replace(temporary_path, file_path)
        finally:
            if os.path.lexists(temporary_path):
                os.remove(temporary_path)

    @classmethod
    def create_checkpoint_symlink(
        cls,
        offloaded: torch.Tensor,
        weight_info: dict,
        offload_dir: str | os.PathLike | None,
    ) -> None:
        assert (
            is_source_process()
        ), "Must call on rank 0 to avoid id collisions between ranks"
        if offload_dir is None:
            raise ValueError(
                "Must provide an `offload_dir` to perform disk offloading "
                "(add `offload_folder` argument to `from_pretrained`)"
            )

        # Warn if dtype mismatch between offloaded meta tensor and weight_info
        weight_info_dtype = getattr(torch, weight_info["dtype"])
        if offloaded.dtype != weight_info_dtype:
            logger.bind(log_once=True).warning(
                f"Dtype mismatch during create_checkpoint_symlink: offloaded meta "
                f"tensor dtype {offloaded.dtype} does not match weight_info dtype "
                f"{weight_info_dtype}."
            )

        # Resolve relative paths to absolute paths for symlink creation
        source_path = Path(weight_info["safetensors_file"]).resolve()
        file_path = cls._get_ct_file_path(offload_dir, offloaded)

        os.symlink(source_path, file_path)
        cls.index[offloaded] = {
            "safetensors_file": file_path,
            "weight_name": weight_info["weight_name"],
            "dtype": weight_info["dtype"],
        }

    @classmethod
    def reserve(
        cls,
        tensor: torch.Tensor,
        offload_dir: str | os.PathLike | None,
        weight_name: str = "weight",
    ) -> tuple[torch.Tensor, str]:
        """
        Reserve a disk-backed slot for `tensor` without writing it.

        Creates a meta placeholder for `tensor`, mints a CT-managed file path
        inside `offload_dir`, and registers the mapping in `cls.index` exactly
        as if `tensor` had been offloaded now. The file itself is NOT written:
        the caller is responsible for eventually writing `weight_name` into
        the returned path as a safetensors file, or discarding the
        reservation. Reads through the cache before the file exists fail
        with FileNotFoundError, mirroring an interrupted write.

        Meant for write-later workflows, such as an asynchronous offload
        writer running off the calling thread: the placeholder can be
        installed in modules right away, while a background worker finalizes
        the file. Only the source rank reserves a slot; distributed peers
        rebuild the metadata through the usual cache exchange when the
        module is installed.

        :param tensor: tensor to reserve a slot for
        :param offload_dir: directory the eventual file lives in
        :param weight_name: key the tensor is written under
        :return: the meta placeholder and the reserved file path
        """
        if offload_dir is None:
            raise ValueError(
                "Must provide an `offload_dir` to reserve a disk offload slot "
                "(add `offload_folder` argument to `from_pretrained`)"
            )
        directory = Path(offload_dir).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        offloaded = send_tensors(tensor, device="meta")
        file_path = cls._get_ct_file_path(directory, offloaded)
        cls.index[offloaded] = {
            "safetensors_file": file_path,
            "weight_name": weight_name,
            "dtype": str(tensor.dtype).removeprefix("torch."),
        }
        assert cls._is_ct_file_path(file_path), f"Attempted to write to {file_path}"
        return offloaded, file_path

    @classmethod
    def _is_ct_file_path(cls, file_path: str) -> bool:
        """Only write and delete files that DiskCache has created"""
        return os.path.basename(file_path).startswith(cls._ct_file_prefix)

    @classmethod
    def _get_ct_file_path(cls, offload_dir: str, offloaded: torch.Tensor) -> str:
        """Create file path with a prefix marking it as modifiable"""
        if offloaded in cls.index:
            return cls.index[offloaded]["safetensors_file"]
        file_name = f"{cls._ct_file_prefix}_{_get_rank()}_{uuid4().hex}.safetensors"
        return os.path.join(offload_dir, file_name)


def _get_safe_open_device(device: "DeviceLikeType") -> str:
    """
    `safetensors.safe_open` does not accept `torch.device` as argument, so
    we must convert from torch.device to a string, while considering accelerator
    device index resolution.

    :param device: torch device to convert
    :return: device string for `safetensors.safe_open`
    """
    device = torch.device(device)
    if is_accelerator_type(device.type):
        # TODO: check if this case can be applied for all non-index accelerators
        if device.type == "mps":
            return f"{device.type}"

        if device.index is None:
            index = torch.accelerator.current_device_index()
        else:
            index = device.index
        return f"{device.type}:{index}"
    else:
        return device.type


def _get_rank() -> int:
    """Get rank, value is zero if not distributed"""
    if dist.is_initialized():
        return dist.get_rank()
    else:
        return 0
