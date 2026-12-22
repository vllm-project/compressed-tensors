# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from typing import Optional

import torch
from compressed_tensors.distributed import is_distributed, is_source_process
from compressed_tensors.offload.cache.disk import DiskCache, _get_safe_open_device
from compressed_tensors.offload.cache.dist_batch import BatchedOffloadMixin
from compressed_tensors.offload.cache.utils import load_disk_tensor_from_offload
from compressed_tensors.offload.utils import send_tensors, to_tensor


class DistributedDiskCache(BatchedOffloadMixin, DiskCache):
    """
    Handles offloading and onloading tensors from/to disk. For more information, see
    `compressed_tensors.offload.cache.disk_cache::DiskCache`.
    """

    _deferred_file_deletions: set[str] = set()

    @classmethod
    def flush_deferred_file_deletions(cls) -> None:
        """Delete queued files after the caller synchronizes all distributed workers."""
        pending = set(cls._deferred_file_deletions)
        for file_path in pending:
            try:
                os.remove(file_path)
            except FileNotFoundError:
                # Another rank may have reclaimed the same stale path first.
                pass
        cls._deferred_file_deletions.difference_update(pending)

    def _remove_file(self, file_path: str) -> None:
        """Queue deletion until the distributed operation reaches its flush point."""
        self._deferred_file_deletions.add(file_path)

    def offload_local(self, tensor: torch.Tensor) -> tuple[torch.Tensor, list]:
        """
        Write tensor data to disk on the source rank.

        :param tensor: tensor on any device
        :return: meta tensor representing the disk offloaded tensor, and the file
            location, dtype and shape used by other ranks to rebuild it
        """
        offloaded = DiskCache.offload(self, tensor)
        weight_info = self.index[offloaded]
        return offloaded, [
            weight_info["safetensors_file"],
            weight_info["weight_name"],
            weight_info["dtype"],
            offloaded.shape,
        ]

    def recv_offload(
        self, tensor: torch.Tensor, metadata: list, memo: Optional[dict] = None
    ) -> torch.Tensor:
        """
        Point a meta tensor at the file written by the source rank.

        :param tensor: this rank's local tensor (often a meta tensor)
        :param metadata: file location, dtype and shape from the source rank
        :param memo: unused, accepted for interface compatibility
        :return: meta tensor representing the disk offloaded tensor
        """
        safetensors_file, weight_name, dtype, src_shape = metadata
        offloaded = send_tensors(tensor, device="meta")
        src_dtype = getattr(torch, dtype)

        # transformers may init params/buffers on non-source (meta) ranks with a
        # different dtype or shape than the checkpoint (e.g. `inv_freq`, or
        # tied/multimodal weights), so rebuild the meta tensor to match the source.
        if offloaded.dtype != src_dtype or offloaded.shape != src_shape:
            empty = torch.empty(src_shape, dtype=src_dtype, device="meta")
            offloaded = to_tensor(empty, offloaded)

        self.index[offloaded] = {
            "safetensors_file": safetensors_file,
            "weight_name": weight_name,
            "dtype": dtype,
        }
        return offloaded

    def stage(
        self,
        offloaded: torch.Tensor | None,
        pin_memory: bool = False,
    ) -> torch.Tensor | None:
        """
        Stage the disk-backed tensor for a later onload.

        Only the source rank reads the file into (optionally pinned) CPU
        memory. Other ranks skip their per-rank copy entirely and read from
        disk directly during `onload` instead. Note that staging on the
        source rank only is safe because staging performs no communication.
        """
        if not is_distributed() or is_source_process():
            return super().stage(offloaded, pin_memory=pin_memory)
        return offloaded

    def onload(self, offloaded: torch.Tensor | None) -> torch.Tensor | None:
        """
        Onload the tensor. The source rank loads from disk (or from its
        staged copy); other ranks hold no staged copy and simply read from
        disk, exactly as distributed disk onload behaves without staging.
        """
        if offloaded is None:
            return None

        if offloaded.is_meta:
            # This rank may hold the `is_staged` flag without a staged copy
            # (only the source rank stages in distributed mode), so read
            # from disk rather than moving a meta tensor.
            weight_info = self.index[offloaded]
            return load_disk_tensor_from_offload(
                weight_info,
                device=_get_safe_open_device(self.onload_device),
                template=offloaded,
            )
        return DiskCache.onload(self, offloaded)

    def __delitem__(self, key: str):
        """
        Remove the offload associated with `key`. If a new file was created to store
        updated tensor data, that new tensor data file is deleted.

        Any references to onloaded tensors held by this class are invalidated.

        :param key: name of tensor to invalidate
        """
        if is_source_process():
            super().__delitem__(key)
        else:
            if not self.onloading_disabled:
                offloaded = self.offloaded_values[key]
                del self.index[offloaded]
            super(DiskCache, self).__delitem__(key)
