# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import os
from typing import Iterable

import torch
import torch.distributed as dist


__all__ = [
    "is_source_process",
    "is_distributed",
    "init_dist",
    "as_broadcastable",
    "wait_for_comms",
    "get_source_rank",
]

SRC_RANK = 0


def get_source_rank() -> int:
    """Get the current source rank for distributed operations."""
    return SRC_RANK


def is_source_process() -> bool:
    return not is_distributed() or dist.get_rank() == SRC_RANK


@contextlib.contextmanager
def set_source_process(src_rank: int):
    """
    Context manager to temporarily designate a different rank as the source process.
    Similar to "is_rank0", this function chooses which rank serves as the source when
    broadcasting. This is useful when work is partioned across ranks, and then results
    need to be broadcasted across ranks from different sources.

    :param src_rank: the rank to designate as the main process within the context
    """
    global SRC_RANK

    restore_rank, SRC_RANK = SRC_RANK, src_rank
    try:
        yield
    finally:
        SRC_RANK = restore_rank


_force_single_threaded = False


def is_distributed() -> bool:
    if _force_single_threaded:
        return False
    return dist.is_available() and dist.is_initialized()


def init_dist():
    if "TORCHELASTIC_RUN_ID" not in os.environ:
        raise ValueError(
            "Cannot find distributed environment. "
            "Please make sure you are using `torchrun --nproc-per-node ...`."
        )

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    accel_type = torch.accelerator.current_accelerator().type
    device = torch.device(f"{accel_type}:{local_rank}")
    torch.accelerator.set_device_index(local_rank)

    if accel_type == "cuda":
        backend = "nccl"
    elif accel_type == "xpu":
        backend = "xccl"
    else:
        backend = "gloo"

    import datetime

    dist.init_process_group(
        backend=backend,
        init_method="env://",
        rank=rank,
        world_size=world_size,
        device_id=device,
        timeout=datetime.timedelta(hours=3),
    )
    dist.barrier()


_FP8_DTYPES = (
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float8_e4m3fnuz,
    torch.float8_e5m2fnuz,
)


def as_broadcastable(tensor: torch.Tensor) -> torch.Tensor:
    """Return a view of the tensor that is compatible with ``dist.broadcast``.

    NCCL does not support broadcasting FP8 dtypes on hardware without sm_90
    (Hopper or later). This function works around the limitation by viewing FP8
    tensors as ``uint8``, which NCCL can broadcast on any hardware. Non-FP8
    tensors are returned unchanged.

    :param tensor: the tensor to prepare for broadcasting
    :return: the original tensor, or a ``uint8`` view if the dtype is FP8
    """
    if tensor.dtype in _FP8_DTYPES:
        return tensor.data.view(torch.uint8)
    else:
        return tensor


def wait_for_comms(pending_comms: Iterable[dist.Work]) -> None:
    """Block until all pending async distributed operations complete.

    Calls `wait()` on each work handle, then clears the list in-place
    so it can be reused for the next batch of operations.

    :param pending_comms: mutable list of async communication handles
        (returned by `dist.reduce`, `dist.broadcast`, etc. with
        `async_op=True`). The list is cleared after all operations
        have completed.
    """
    for comm in pending_comms:
        comm.wait()

    pending_comms.clear()
