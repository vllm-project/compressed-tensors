# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.distributed as dist
from tests.test_offload import conftest
from tests.test_offload.conftest import assert_device_equal, torchrun


@pytest.mark.unit
def test_assert_device_equal_without_accelerator(monkeypatch):
    """CPU-only runs compare CPU devices without querying an accelerator index."""
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: None)
    monkeypatch.setattr(
        torch.accelerator,
        "current_device_index",
        lambda: pytest.fail("CPU-only comparison must not query an accelerator index"),
    )

    assert_device_equal(torch.device("cpu"), torch.device("cpu"))


@pytest.mark.unit
@pytest.mark.parametrize("auto_init", [True, False])
@pytest.mark.parametrize("raise_in_test", [True, False])
def test_torchrun_cleans_up_process_group(
    tmp_path, monkeypatch, auto_init, raise_in_test
):
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "test-worker")

    def init_group(*args):
        dist.init_process_group(
            backend="gloo",
            init_method=(tmp_path / "store").as_uri(),
            rank=0,
            world_size=1,
        )

    monkeypatch.setattr(conftest, "_init_test_dist", init_group)

    @torchrun(world_size=1, init_dist=auto_init)
    def run_test():
        if not auto_init:
            init_group()
        dist.barrier()
        if raise_in_test:
            raise ValueError("test failure")

    try:
        if raise_in_test:
            with pytest.raises(ValueError, match="test failure"):
                run_test()
        else:
            run_test()
        assert not dist.is_initialized()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
