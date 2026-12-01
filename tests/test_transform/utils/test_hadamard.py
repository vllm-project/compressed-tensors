# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from compressed_tensors.transform.utils.hadamard import (
    _matmul_hadU,
    deterministic_hadamard_matrix,
    is_pow2,
    random_hadamard_matrix,
)
from tests.testing_utils import requires_gpu


_sizes_to_test = [
    768,  # gpt2 small
    1024,  # gpt2 medium
    1280,  # qwen_2_5_vl vision
    1600,  # gpt2 xl
    2048,  # gpt3 small
    3584,  # qwen_2_5_vl
    3840,  # qwen_2_5_vl vision qkv
    4096,  # llama3
    7168,  # deepseek_v3
    14336,  # llama3 intermediate
    18432,  # deepseek_v3 intermediate
    18944,  # qwen_2_5_vl intermediate
]
_atol = 1e-1  # bfloat16 is low precision for large matrices


@pytest.mark.parametrize("size", [1, 4, 12, 172, 256, 512, 688, 1024])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize(
    "device",
    [
        torch.device("cpu"),
        pytest.param(
            torch.accelerator.current_accelerator(),
            marks=requires_gpu(1),
            id="accelerator",
        ),
    ],
)
def test_random_hadamard_matches_diagonal_transform(size, dtype, device):
    generator = torch.Generator().manual_seed(42)
    reference_generator = torch.Generator().manual_seed(42)
    for _ in range(2):
        signs = torch.randint(
            0, 2, (size,), dtype=dtype, generator=reference_generator
        ).to(device)
        # The general butterfly/matmul transform is an independent reference for
        # the constructor, including non-symmetric stored Hadamard matrices.
        expected = _matmul_hadU(torch.diag(signs * 2 - 1))
        actual = random_hadamard_matrix(size, dtype, device, generator)
        assert torch.equal(actual, expected)
        assert actual.dtype == dtype
        assert actual.device == expected.device
        assert actual.is_contiguous()
        assert torch.equal(generator.get_state(), reference_generator.get_state())


@pytest.mark.parametrize("size", [1, 172, 688, 2048])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_random_hadamard_meta(size, dtype):
    generator = torch.Generator().manual_seed(42)
    reference_generator = torch.Generator().manual_seed(42)
    torch.randint(0, 2, (size,), dtype=dtype, generator=reference_generator)
    actual = random_hadamard_matrix(size, dtype, torch.device("meta"), generator)
    assert actual.is_meta
    assert actual.shape == (size, size)
    assert actual.dtype == dtype
    assert torch.equal(generator.get_state(), reference_generator.get_state())


@pytest.mark.parametrize("size", [0, 3, 258])
def test_random_hadamard_unsupported_size(size):
    with pytest.raises(
        ValueError, match=f"Cannot construct random hadamard matrix of size {size}"
    ):
        random_hadamard_matrix(size)


@requires_gpu
@pytest.mark.parametrize("size", _sizes_to_test)
def test_random_hadamard_matrix_compliant(size):
    # (H / sqrt(n))(H.T / sqrt(n)) == I
    matrix = random_hadamard_matrix(size, device="cuda")
    product = (matrix @ matrix.T) / matrix.size(0)
    eye = torch.eye(size, dtype=product.dtype, device="cuda")
    assert torch.allclose(product, eye, atol=_atol)


def test_random_hadamard_generator():
    # check that generation is deterministic with a seed
    generator = torch.Generator().manual_seed(42)
    one = random_hadamard_matrix(2048, gen=generator)
    two = random_hadamard_matrix(2048, gen=generator)

    one_true = torch.tensor(
        [
            [-1, -1, -1],
            [+1, -1, +1],
            [-1, -1, +1],
        ]
    )
    two_true = torch.tensor(
        [
            [-1, -1, -1],
            [-1, +1, -1],
            [+1, +1, -1],
        ]
    )

    assert torch.all(one[:3, :3].sign() == one_true.sign())
    assert torch.all(two[:3, :3].sign() == two_true.sign())


@requires_gpu
@pytest.mark.parametrize("size", _sizes_to_test)
def test_deterministic_hadamard_compliant(size):
    if not is_pow2(size):
        with pytest.raises(ValueError):
            matrix = deterministic_hadamard_matrix(size, device="cuda")
        return

    # (H / sqrt(n))(H.T / sqrt(n)) == I
    matrix = deterministic_hadamard_matrix(size, device="cuda")
    product = (matrix @ matrix.T) / matrix.size(0)
    eye = torch.eye(size, dtype=product.dtype, device="cuda")
    assert torch.allclose(product, eye, atol=_atol)
