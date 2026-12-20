import pytest
import torch
from torch.nn import Module
from compressed_tensors.offload.store import (
    CPUBackend,
    DiskBackend,
    Init,
    MissingHomeError,
    TensorStore,
)


def _linear():
    torch.manual_seed(0)
    return torch.nn.Linear(4, 4)


@pytest.fixture(autouse=True)
def no_grad():
    with torch.no_grad():
        yield


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["cpu", "disk"])
def test_adopt_onload_writeback(backend, tmp_path):
    module = _linear()
    original = module.weight.detach().clone()
    weight = module.weight
    store = TensorStore(CPUBackend() if backend == "cpu" else DiskBackend(tmp_path))

    store.adopt(module)
    assert module.weight.is_meta

    with store.onload([module], "cpu"):
        assert torch.equal(module.weight, original)
        module.weight.mul_(2)

    assert module.weight.is_meta
    assert module.weight is weight  # parameter identity is preserved
    with store.onload([module], "cpu"):
        assert torch.equal(module.weight, original * 2)


@pytest.mark.unit
def test_tied_tensors_share_home():
    a, b = _linear(), _linear()
    b.weight = a.weight
    store = TensorStore()
    store.adopt(torch.nn.ModuleList([a, b]))
    assert store.home(a, "weight") is store.home(b, "weight")


@pytest.mark.unit
def test_derived_restructure():
    """A restructure describes its new tensors as a function of the original's"""
    norm = torch.nn.Module()
    norm.weight = torch.nn.Parameter(torch.zeros(4))
    store = TensorStore()
    store.adopt(norm)

    converted = torch.nn.Module()
    converted.weight = torch.nn.Parameter(torch.empty(4, device="meta"))
    store.derive(
        lambda w: {"weight": 1 + w},
        [store.home(norm, "weight")],
        {"weight": (converted, "weight")},
    )

    with store.onload([converted], "cpu"):
        assert torch.equal(converted.weight, torch.ones(4))
        converted.weight.add_(1)

    # derived homes become stored homes once written back
    with store.onload([converted], "cpu"):
        assert torch.equal(converted.weight, torch.full((4,), 2.0))


@pytest.mark.unit
def test_new_tensors_and_init_homes():
    module = _linear()
    store = TensorStore()
    store.adopt(module)

    module.weight_scale = torch.nn.Parameter(torch.empty(4, 1, device="meta"))
    with pytest.raises(MissingHomeError):
        with store.onload([module], "cpu"):
            pass

    store.register(
        module,
        "weight_scale",
        Init(shape=torch.Size([4, 1]), dtype=torch.float32, fill=1),
    )
    with store.onload([module], "cpu"):
        assert torch.equal(module.weight_scale, torch.ones(4, 1))
        module.weight_zero_point = torch.nn.Parameter(torch.zeros(4, 1))

    # tensors created within a scope are adopted on exit
    assert store.home(module, "weight_zero_point") is not None


@pytest.mark.unit
def test_finalizer_runs_before_writeback():
    module = _linear()
    store = TensorStore()
    store.adopt(module)

    def finalizer(module: Module):
        module.weight.zero_()

    store.add_finalizer(module, finalizer)

    with store.onload([module], "cpu"):
        pass
    with store.onload([module], "cpu"):
        assert torch.count_nonzero(module.weight) == 0
