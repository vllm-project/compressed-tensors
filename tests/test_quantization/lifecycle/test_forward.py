# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest
import torch
from compressed_tensors.quantization.lifecycle.forward import (
    _process_quantization,
    fake_quantize,
    forward_quantize,
    set_forward_quantized,
)
from compressed_tensors.quantization.lifecycle.forward_helpers import (
    _dequantize,
    _is_fp8_supported,
    _quantize,
    _quantize_dequantize,
)
from compressed_tensors.quantization.lifecycle.initialize import (
    initialize_module_for_quantization,
)
from compressed_tensors.quantization.quant_args import (
    DynamicType,
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from compressed_tensors.quantization.quant_config import QuantizationStatus
from compressed_tensors.quantization.utils.helpers import calculate_range
from compressed_tensors.utils.impl_backend import ImplBackend
from tests.testing_utils import requires_gpu
from torch.nn import Embedding, Linear


def _to_accel(x):
    return x.to(torch.accelerator.current_accelerator()) if x is not None else None


def test_set_forward_quantized():
    layer = Linear(4, 4)
    func_forward = layer.forward.__func__

    # check that the forward call is overwritten
    set_forward_quantized(layer)
    assert not func_forward == layer.forward.__func__


def test_set_forward_quantized_embedding():
    """Test that set_forward_quantized works with Embedding modules"""
    embedding = Embedding(num_embeddings=10, embedding_dim=4)
    func_forward = embedding.forward.__func__

    # check that the forward call is overwritten
    set_forward_quantized(embedding)
    assert not func_forward == embedding.forward.__func__


def test_set_forward_quantized_embedding_no_quantization():
    """
    Test forward pass of Embedding when quantization is disabled or
    scheme is not set
    """
    embedding = Embedding(num_embeddings=10, embedding_dim=4)
    set_forward_quantized(embedding)

    input_indices = torch.tensor([0, 1, 2, 3])
    expected_output = torch.nn.functional.embedding(input_indices, embedding.weight)

    # Without quantization scheme, should behave like normal embedding
    output = embedding(input_indices)
    assert torch.allclose(output, expected_output)


def test_set_forward_quantized_embedding_with_weight_quantization(
    mock_per_tensor_calibration, create_quantization_scheme
):
    """Test forward pass with weight quantization on Embedding module"""
    num_bits = 8
    embedding = Embedding(num_embeddings=10, embedding_dim=4)
    embedding.weight.data *= 10

    quantization_scheme = create_quantization_scheme(
        targets=["*"],
        weights=QuantizationArgs(num_bits=num_bits, symmetric=True),
    )

    # initialize_module_for_quantization calls set_forward_quantized
    initialize_module_for_quantization(embedding, quantization_scheme)
    embedding.quantization_status = QuantizationStatus.CALIBRATION

    # Calibrate weights
    mock_per_tensor_calibration(embedding, "weight", value=embedding.weight.data)

    # Forward pass should quantize weights
    input_indices = torch.tensor([0, 1, 2, 3])
    output = embedding(input_indices)
    assert output.shape == (4, 4)

    # Output should be different from unquantized forward
    unquantized_output = torch.nn.functional.embedding(input_indices, embedding.weight)
    assert not torch.allclose(output, unquantized_output, atol=1e-3)


def test_set_forward_quantized_no_quantization():
    """Test forward pass when quantization is disabled or scheme is not set"""
    layer = Linear(4, 4)
    set_forward_quantized(layer)

    input_tensor = torch.randn(2, 4)
    expected_output = torch.nn.functional.linear(input_tensor, layer.weight, layer.bias)

    # Without quantization scheme, should behave like normal linear
    output = layer(input_tensor)
    assert torch.allclose(output, expected_output)


def test_set_forward_quantized_disabled():
    """Test forward pass when quantization_enabled is False"""
    layer = Linear(4, 4)
    set_forward_quantized(layer)

    # Set up quantization but disable it
    layer.quantization_enabled = False
    layer.quantization_scheme = torch.nn.Module()  # dummy scheme
    layer.quantization_status = QuantizationStatus.INITIALIZED

    input_tensor = torch.randn(2, 4)
    expected_output = torch.nn.functional.linear(input_tensor, layer.weight, layer.bias)

    # With quantization disabled, should behave like normal linear
    output = layer(input_tensor)
    assert torch.allclose(output, expected_output)


@pytest.mark.parametrize(
    "quantization_status",
    [
        QuantizationStatus.INITIALIZED,
        QuantizationStatus.CALIBRATION,
        QuantizationStatus.FROZEN,
    ],
)
def test_set_forward_quantized_with_input_activations(
    mock_per_tensor_calibration, create_quantization_scheme, quantization_status
):
    """Test forward pass with input activation quantization"""
    num_bits = 8
    layer = Linear(4, 4)
    layer.weight.data *= 10

    quantization_scheme = create_quantization_scheme(
        targets=["*"],
        input_activations=QuantizationArgs(num_bits=num_bits, symmetric=True),
    )

    # initialize_module_for_quantization calls set_forward_quantized
    initialize_module_for_quantization(layer, quantization_scheme)
    layer.quantization_status = quantization_status

    # Calibrate input activations
    input_tensor = torch.randn(2, 4)
    mock_per_tensor_calibration(layer, "input", value=input_tensor)

    # Forward pass should quantize inputs
    output = layer(input_tensor)
    assert output.shape == (2, 4)
    # Output should be different from unquantized forward
    unquantized_output = torch.nn.functional.linear(
        input_tensor, layer.weight, layer.bias
    )
    assert not torch.allclose(output, unquantized_output, atol=1e-3)


@pytest.mark.parametrize(
    "quantization_status",
    [
        QuantizationStatus.INITIALIZED,
        QuantizationStatus.CALIBRATION,
    ],
)
def test_set_forward_quantized_with_weight_quantization(
    mock_per_tensor_calibration, create_quantization_scheme, quantization_status
):
    """Test forward pass with weight quantization (non-FROZEN status)"""
    num_bits = 8
    layer = Linear(4, 4)
    layer.weight.data *= 10

    quantization_scheme = create_quantization_scheme(
        targets=["*"],
        weights=QuantizationArgs(num_bits=num_bits, symmetric=True),
    )

    # initialize_module_for_quantization calls set_forward_quantized
    initialize_module_for_quantization(layer, quantization_scheme)
    layer.quantization_status = quantization_status

    # Calibrate weights
    mock_per_tensor_calibration(layer, "weight", value=layer.weight.data)

    # Forward pass should quantize weights
    input_tensor = torch.randn(2, 4)
    output = layer(input_tensor)
    assert output.shape == (2, 4)


def test_set_forward_quantized_compressed_status(
    mock_per_tensor_calibration, create_quantization_scheme
):
    """Test that weight quantization is skipped when status is FROZEN"""
    num_bits = 8
    layer = Linear(4, 4)
    layer.weight.data *= 10

    quantization_scheme = create_quantization_scheme(
        targets=["*"],
        weights=QuantizationArgs(num_bits=num_bits, symmetric=True),
    )

    # initialize_module_for_quantization calls set_forward_quantized
    initialize_module_for_quantization(layer, quantization_scheme)
    layer.quantization_status = QuantizationStatus.COMPRESSED

    # Calibrate weights
    mock_per_tensor_calibration(layer, "weight", value=layer.weight.data)

    # Forward pass should NOT quantize weights due to FROZEN status
    input_tensor = torch.randn(2, 4)
    output = layer(input_tensor)
    expected_output = torch.nn.functional.linear(input_tensor, layer.weight, layer.bias)
    assert torch.allclose(output, expected_output)


@pytest.mark.parametrize("quant_type", [QuantizationType.INT, QuantizationType.FLOAT])
@pytest.mark.parametrize("shape", [(2, 2), (1, 2, 2), (1, 1, 2, 2)])
def test_dynamic_token_quantization_is_independent_per_token(
    create_quantization_scheme, quant_type, shape
):
    layer = Linear(2, 2, bias=False, device="cpu")
    with torch.no_grad():
        layer.weight.copy_(torch.eye(2))
    args = QuantizationArgs(
        num_bits=8, type=quant_type, strategy=QuantizationStrategy.TOKEN, dynamic=True
    )
    scheme = create_quantization_scheme(targets=["Linear"], input_activations=args)
    initialize_module_for_quantization(layer, scheme)

    tokens = torch.tensor([[0.125, 0.25], [512.0, 512.0]])
    expected = torch.cat([layer(token) for token in tokens.split(1)]).reshape(shape)
    torch.testing.assert_close(layer(tokens.reshape(shape)), expected)


def test_set_forward_quantized_with_output_activations(
    mock_per_tensor_calibration, create_quantization_scheme
):
    """Test forward pass with output activation quantization"""
    num_bits = 8
    layer = Linear(4, 4)
    layer.weight.data *= 10

    quantization_scheme = create_quantization_scheme(
        targets=["*"],
        output_activations=QuantizationArgs(num_bits=num_bits, symmetric=True),
    )

    # initialize_module_for_quantization calls set_forward_quantized
    initialize_module_for_quantization(layer, quantization_scheme)
    layer.quantization_status = QuantizationStatus.CALIBRATION

    # Need to calibrate output activations
    input_tensor = torch.randn(2, 4)
    output_sample = torch.nn.functional.linear(input_tensor, layer.weight, layer.bias)
    mock_per_tensor_calibration(layer, "output", value=output_sample)

    # Forward pass should quantize outputs
    output = layer(input_tensor)
    assert output.shape == (2, 4)


def test_set_forward_quantized_full_quantization(
    mock_per_tensor_calibration, create_quantization_scheme
):
    """Test forward pass with input, weight, and output quantization enabled"""
    num_bits = 8
    layer = Linear(4, 4)
    layer.weight.data *= 10

    quantization_scheme = create_quantization_scheme(
        targets=["*"],
        input_activations=QuantizationArgs(num_bits=num_bits, symmetric=True),
        weights=QuantizationArgs(num_bits=num_bits, symmetric=True),
        output_activations=QuantizationArgs(num_bits=num_bits, symmetric=True),
    )

    # initialize_module_for_quantization calls set_forward_quantized
    initialize_module_for_quantization(layer, quantization_scheme)
    layer.quantization_status = QuantizationStatus.CALIBRATION

    # Calibrate all components
    input_tensor = torch.randn(2, 4)
    mock_per_tensor_calibration(layer, "weight", value=layer.weight.data)
    mock_per_tensor_calibration(layer, "input", value=input_tensor)
    output_sample = torch.nn.functional.linear(input_tensor, layer.weight, layer.bias)
    mock_per_tensor_calibration(layer, "output", value=output_sample)

    # Forward pass should quantize all components
    output = layer(input_tensor)
    assert output.shape == (2, 4)
    # Should be significantly different from unquantized
    unquantized_output = torch.nn.functional.linear(
        input_tensor, layer.weight, layer.bias
    )
    assert not torch.allclose(output, unquantized_output, atol=1e-2)


@pytest.mark.parametrize("quantization_status", ["initialized", "calibration"])
def test_forward_quantize(
    mock_per_tensor_calibration, create_quantization_scheme, quantization_status
):
    num_bits = 8
    quantization_scheme = create_quantization_scheme(
        targets=["*"],
        weights=QuantizationArgs(num_bits=num_bits, symmetric=True),
        input_activations=QuantizationArgs(num_bits=num_bits, symmetric=True),
    )
    quantization_args = QuantizationArgs(num_bits=num_bits, symmetric=True)
    layer = Linear(4, 4)
    layer.weight.data *= 100

    dummy_tensor = torch.randn(8, 4)  # (num_tokens, num_features)
    layer.quantization_status = QuantizationStatus(quantization_status)

    # only calibration updates the scale and zero-point
    if layer.quantization_status == QuantizationStatus.INITIALIZED:
        # Init zp and scales
        initialize_module_for_quantization(layer, quantization_scheme)
        # mock weight calibration
        mock_per_tensor_calibration(layer, "weight", value=layer.weight.data)
        # call quant/dequant on weights
        out = forward_quantize(layer, layer.weight, "weight", quantization_args)
        assert torch.allclose(out, layer.weight.data, atol=0.2)
    elif layer.quantization_status == QuantizationStatus.CALIBRATION:
        # init zp/scales
        initialize_module_for_quantization(layer, quantization_scheme)
        # run weight and input calibration
        mock_per_tensor_calibration(layer, "weight", value=layer.weight.data)
        mock_per_tensor_calibration(layer, "input", value=dummy_tensor)
        # call quant/dequant on inputs
        out = forward_quantize(layer, dummy_tensor, "input", quantization_args)
        assert torch.allclose(out, dummy_tensor, atol=0.2)


@pytest.mark.parametrize(
    "num_bits,type,strategy,group_size,scale,zero_point,global_scale",
    [
        (
            4,
            "int",
            QuantizationStrategy.TENSOR,
            None,
            torch.rand((1,)) * 0.01,
            torch.zeros((1,)),
            None,
        ),
        (
            4,
            "int",
            QuantizationStrategy.GROUP,
            128,
            torch.rand((512, 8)) * 0.01,
            torch.zeros((512, 8)),
            None,
        ),
        (
            8,
            "float",
            QuantizationStrategy.TENSOR,
            None,
            torch.rand((1,)) * 0.01,
            torch.zeros((1,)),
            None,
        ),
        (
            8,
            "float",
            QuantizationStrategy.GROUP,
            128,
            torch.rand((512, 8)) * 0.01,
            torch.zeros((512, 8)),
            None,
        ),
        (
            8,
            "int",
            QuantizationStrategy.GROUP,
            128,
            torch.rand((512, 8)) * 0.01,
            torch.zeros((512, 8)),
            None,
        ),
    ],
)
def test_fake_quantize_2d(
    num_bits, type, strategy, group_size, scale, zero_point, global_scale
):
    args = QuantizationArgs(
        num_bits=num_bits, type=type, strategy=strategy, group_size=group_size
    )

    x = torch.rand((512, 1024))
    fake_quantize(
        x=x,
        scale=scale,
        zero_point=zero_point,
        args=args,
        global_scale=global_scale,
    )  # note that reconstruction loss is bad for uncalibrated scales


def test_process_quantization_block_static():
    """
    Static block quantization (QuantizationStrategy.BLOCK) should split a 2D tensor
    into blocks, quantize each block, and reassemble without changing shape.
    """
    rows, cols = 8, 8
    bh, bw = 2, 4
    x = torch.randn(rows, cols)
    args = QuantizationArgs(
        num_bits=8,
        type="float",
        strategy=QuantizationStrategy.BLOCK,
        symmetric=True,
        dynamic=False,
        block_structure=[bh, bw],
    )
    num_rb = math.ceil(rows / bh)
    num_cb = math.ceil(cols / bw)
    scale = torch.rand(num_rb, num_cb) + 0.1
    zp = torch.zeros_like(scale)
    q_min, q_max = calculate_range(args, x.device)
    out = _process_quantization(
        x=x,
        scale=scale,
        zero_point=zp,
        args=args,
        do_quantize=True,
        do_dequantize=False,
        dtype=None,
        global_scale=None,
    )
    assert out.shape == x.shape
    # full fake-quantize roundtrip
    out2 = _process_quantization(
        x=x,
        scale=scale,
        zero_point=zp,
        args=args,
        do_quantize=True,
        do_dequantize=True,
        dtype=None,
        global_scale=None,
    )
    assert out2.shape == x.shape


@pytest.mark.parametrize(
    "rows,cols,block_height,block_width",
    [
        (4544, 768, 128, 128),  # Falcon-7B dimensions: 4544 = 64*71
        (100, 200, 128, 128),  # Both dimensions not divisible
        (256, 300, 128, 128),  # Only cols not divisible
        (300, 256, 128, 128),  # Only rows not divisible
        (127, 127, 128, 128),  # Both dimensions smaller than block size
        (1, 1, 128, 128),  # Minimal tensor
    ],
)
def test_process_quantization_block_non_divisible(
    rows, cols, block_height, block_width
):
    """
    Block quantization should handle tensor dimensions that are not divisible
    by the block size by padding internally.
    """
    x = torch.randn(rows, cols)
    args = QuantizationArgs(
        num_bits=8,
        type="float",
        strategy=QuantizationStrategy.BLOCK,
        symmetric=True,
        dynamic=False,
        block_structure=[block_height, block_width],
    )
    # Calculate number of blocks (with ceiling division for padding)
    num_rb = math.ceil(rows / block_height)
    num_cb = math.ceil(cols / block_width)
    scale = torch.rand(num_rb, num_cb) + 0.1
    zp = torch.zeros_like(scale)

    # Should NOT raise ValueError anymore
    out = _process_quantization(
        x=x,
        scale=scale,
        zero_point=zp,
        args=args,
        do_quantize=True,
        do_dequantize=False,
        dtype=None,
        global_scale=None,
    )
    # Output shape should match original input shape
    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"

    # Full fake-quantize roundtrip
    out2 = _process_quantization(
        x=x,
        scale=scale,
        zero_point=zp,
        args=args,
        do_quantize=True,
        do_dequantize=True,
        dtype=None,
        global_scale=None,
    )
    assert out2.shape == x.shape, f"Expected {x.shape}, got {out2.shape}"


@pytest.mark.parametrize(
    "rows,cols,block_height,block_width",
    [
        (100, 200, 128, 128),  # Both dimensions not divisible
        (256, 300, 128, 128),  # Only cols not divisible
        (300, 256, 128, 128),  # Only rows not divisible
        (127, 127, 128, 128),  # Both dimensions smaller than block size
    ],
)
def test_process_quantization_block_non_divisible_values(
    rows, cols, block_height, block_width
):
    """
    Verify that block quantization with non-divisible dimensions produces
    correct values. Using uniform input (ones) with scale=1.0 should result
    in zero quantization loss.
    """
    # Use uniform values - quantization with scale=1.0 should be lossless
    x = torch.ones(rows, cols)
    args = QuantizationArgs(
        num_bits=8,
        type="float",
        strategy=QuantizationStrategy.BLOCK,
        symmetric=True,
        dynamic=False,
        block_structure=[block_height, block_width],
    )
    num_rb = math.ceil(rows / block_height)
    num_cb = math.ceil(cols / block_width)
    # Use scale=1.0 for lossless quantization of values within FP8 range
    scale = torch.ones(num_rb, num_cb)
    zp = torch.zeros_like(scale)

    # Full fake-quantize roundtrip should preserve values exactly
    out = _process_quantization(
        x=x,
        scale=scale,
        zero_point=zp,
        args=args,
        do_quantize=True,
        do_dequantize=True,
        dtype=None,
        global_scale=None,
    )

    # Values should match input (no quantization loss for uniform values)
    assert out.shape == x.shape, f"Expected shape {x.shape}, got {out.shape}"
    assert torch.allclose(
        out, x, atol=1e-6
    ), f"Values mismatch: expected all ones, got min={out.min()}, max={out.max()}"

    # Test with a different uniform value
    x_val = torch.full((rows, cols), 0.5)
    out_val = _process_quantization(
        x=x_val,
        scale=scale,
        zero_point=zp,
        args=args,
        do_quantize=True,
        do_dequantize=True,
        dtype=None,
        global_scale=None,
    )
    assert torch.allclose(
        out_val, x_val, atol=1e-6
    ), f"Values mismatch for 0.5: got min={out_val.min()}, max={out_val.max()}"


@requires_gpu
@pytest.mark.parametrize(
    "device",
    [
        torch.device("cpu"),
        torch.device("meta"),
        torch.accelerator.current_accelerator(),
    ],
)
@pytest.mark.parametrize(
    "num_bits,type,symmetric,global_scale,group_size",
    [
        # Tensor-level quantization (group_size=None)
        (8, "int", True, None, None),
        (8, "int", False, None, None),
        (4, "int", True, None, None),
        (4, "float", True, None, None),  # FP4
        (8, "float", True, None, None),
        (8, "float", True, torch.tensor([2.0]), None),
        (8, "int", False, torch.tensor([2.0]), None),
        # Group quantization
        (8, "int", True, None, 128),
        (8, "int", False, None, 128),
        (4, "int", True, None, 128),
        (4, "float", True, None, 128),  # FP4
        (8, "float", True, None, 128),
        (8, "float", True, torch.tensor([2.0]), 128),
        (8, "int", False, torch.tensor([2.0]), 128),
        (8, "int", True, None, 64),
        (8, "int", False, None, 256),
    ],
)
def test_quantize_dequantize_matches_sequential(
    num_bits, type, symmetric, global_scale, group_size, device
):
    """Verify that the fused _quantize_dequantize produces identical output
    to calling _quantize then _dequantize sequentially."""
    if device.type == "cpu" and type == "float" and num_bits == 4:
        pytest.skip("FP4 on CPU is slow, only test on accelerator")

    num_rows = 512
    num_cols = 1024

    if group_size is None:
        strategy = QuantizationStrategy.TENSOR
        args = QuantizationArgs(
            num_bits=num_bits,
            type=type,
            symmetric=symmetric,
            strategy=strategy,
        )
        x = torch.randn(num_rows, num_cols, device=device)
        scale = (torch.rand(1) * 0.01 + 0.001).to(device)
        zero_point = None if symmetric else torch.tensor([3.0], device=device)
    else:
        strategy = QuantizationStrategy.GROUP
        num_groups = num_cols // group_size
        args = QuantizationArgs(
            num_bits=num_bits,
            type=type,
            symmetric=symmetric,
            strategy=strategy,
            group_size=group_size,
        )
        x = torch.randn(num_rows, num_groups, group_size, device=device)
        scale = torch.rand(num_rows, num_groups, 1, device=device) * 0.01 + 0.001
        zero_point = (
            None
            if symmetric
            else torch.zeros(num_rows, num_groups, 1, device=device) + 3.0
        )

    q_min, q_max = calculate_range(args, torch.device(device))
    if global_scale is not None:
        global_scale = global_scale.to(device)

    # sequential: quantize then dequantize
    scale_ground_dequant = scale.clone()
    zero_point_dequant = zero_point.clone() if zero_point is not None else None

    q = _quantize(
        x=x,
        scale=scale,
        zero_point=zero_point,
        q_min=q_min,
        q_max=q_max,
        args=args,
        global_scale=global_scale,
    )
    sequential_out = _dequantize(
        x_q=q,
        scale=scale_ground_dequant,
        zero_point=zero_point_dequant,
        global_scale=global_scale,
    )

    # fused
    fused_out = _quantize_dequantize(
        x=x,
        scale=scale,
        zero_point=zero_point,
        q_min=q_min,
        q_max=q_max,
        args=args,
        global_scale=global_scale,
    )

    if device.type == "meta":
        assert (
            sequential_out.dtype == fused_out.dtype
            and sequential_out.shape == fused_out.shape
        )
        return

    if type == "int":
        atol, rtol = 1.0, 0  # allow +/-1 due to rounding corner cases
    else:
        atol, rtol = 1e-5, 0.15

    assert torch.allclose(sequential_out, fused_out, atol=atol, rtol=rtol), (
        f"Mismatch: max diff = {(sequential_out - fused_out).abs().max().item()}, "
        f"atol={atol}, rtol={rtol}"
    )


@pytest.mark.parametrize(
    "num_bits,type,symmetric,global_scale,group_size",
    [
        # Tensor-level quantization (group_size=None)
        (8, "int", True, None, None),
        (8, "int", False, None, None),
        (4, "int", True, None, None),
        (4, "float", True, None, None),  # FP4
        (8, "float", True, None, None),
        (8, "float", True, torch.tensor([2.0]), None),
        (8, "int", False, torch.tensor([2.0]), None),
        # Group quantization
        (8, "int", True, None, 128),
        (8, "int", False, None, 128),
        (4, "int", True, None, 128),
        (4, "float", True, None, 128),  # FP4
        (8, "float", True, None, 128),
        (8, "float", True, torch.tensor([2.0]), 128),
        (8, "int", False, torch.tensor([2.0]), 128),
        (8, "int", True, None, 64),
        (8, "int", False, None, 256),
    ],
)
@requires_gpu
def test_quantize_triton_matches_cpu(
    num_bits, type, symmetric, global_scale, group_size
):
    """Verify that the accelerator quantization path matches the CPU path."""

    num_rows = 512
    num_cols = 1024

    if group_size is None:
        strategy = QuantizationStrategy.TENSOR
        args = QuantizationArgs(
            num_bits=num_bits,
            type=type,
            symmetric=symmetric,
            strategy=strategy,
        )
        x_cpu = torch.randn(num_rows, num_cols)
        scale_cpu = torch.rand(1) * 0.01 + 0.001
        zero_point_cpu = None if symmetric else torch.tensor([3.0])
    else:
        strategy = QuantizationStrategy.GROUP
        num_groups = num_cols // group_size
        args = QuantizationArgs(
            num_bits=num_bits,
            type=type,
            symmetric=symmetric,
            strategy=strategy,
            group_size=group_size,
        )
        x_cpu = torch.randn(num_rows, num_groups, group_size)
        scale_cpu = torch.rand(num_rows, num_groups, 1) * 0.01 + 0.001
        zero_point_cpu = (
            None if symmetric else torch.zeros(num_rows, num_groups, 1) + 3.0
        )

    global_scale_cpu = global_scale.clone() if global_scale is not None else None
    q_min_cpu, q_max_cpu = calculate_range(args, torch.device("cpu"))

    # Copy to the active accelerator and run the accelerated path.
    x_accel = _to_accel(x_cpu)
    scale_accel = _to_accel(scale_cpu)
    zero_point_accel = _to_accel(zero_point_cpu)
    global_scale_accel = _to_accel(global_scale_cpu)
    q_min_accel, q_max_accel = calculate_range(
        args, torch.accelerator.current_accelerator()
    )

    # Run CPU (non-Triton) path
    cpu_out = _quantize(
        x=x_cpu,
        scale=scale_cpu,
        zero_point=zero_point_cpu,
        q_min=q_min_cpu,
        q_max=q_max_cpu,
        args=args,
        global_scale=global_scale_cpu,
    )

    accel_out = _quantize(
        x=x_accel,
        scale=scale_accel,
        zero_point=zero_point_accel,
        q_min=q_min_accel,
        q_max=q_max_accel,
        args=args,
        global_scale=global_scale_accel,
    )

    # Compare results (bring accelerator output back to CPU)
    accel_out_cpu = accel_out.cpu()

    # For int types, there are edge cases where a <1e-5 difference gets
    # rounded to a different integer on CPU and GPU.
    if type == "int":
        atol, rtol = 1.0, 0
    else:
        atol, rtol = 1e-5, 0.15

    assert torch.allclose(cpu_out, accel_out_cpu, atol=atol, rtol=rtol), (
        f"Mismatch between CPU and accelerator paths: max diff = "
        f"{(cpu_out - accel_out_cpu).abs().max().item()}"
    )


@pytest.mark.parametrize(
    "num_bits,type,symmetric,global_scale,group_size",
    [
        # Tensor-level quantization (group_size=None)
        (8, "int", True, None, None),
        (8, "int", False, None, None),
        (4, "int", True, None, None),
        (4, "float", True, None, None),  # FP4
        (8, "float", True, None, None),
        (8, "float", True, torch.tensor([2.0]), None),
        (8, "int", False, torch.tensor([2.0]), None),
        # Group quantization
        (8, "int", True, None, 128),
        (8, "int", False, None, 128),
        (4, "int", True, None, 128),
        (4, "float", True, None, 128),  # FP4
        (8, "float", True, None, 128),
        (8, "float", True, torch.tensor([2.0]), 128),
        (8, "int", False, torch.tensor([2.0]), 128),
        (8, "int", True, None, 64),
        (8, "int", False, None, 256),
    ],
)
@requires_gpu
def test_quantize_triton_matches_cpu_non_contiguous(
    num_bits, type, symmetric, global_scale, group_size
):
    """Verify that the accelerator path matches CPU on non-contiguous tensors."""

    num_rows = 512
    num_cols = 1024

    if group_size is None:
        strategy = QuantizationStrategy.TENSOR
        args = QuantizationArgs(
            num_bits=num_bits,
            type=type,
            symmetric=symmetric,
            strategy=strategy,
        )
        # Create non-contiguous tensor via transpose
        x_base = torch.randn(num_cols, num_rows)
        x_cpu = x_base.t()
        assert not x_cpu.is_contiguous(), "Test requires non-contiguous tensor"
        scale_cpu = torch.rand(1) * 0.01 + 0.001
        zero_point_cpu = None if symmetric else torch.tensor([3.0])
    else:
        strategy = QuantizationStrategy.GROUP
        num_groups = num_cols // group_size
        args = QuantizationArgs(
            num_bits=num_bits,
            type=type,
            symmetric=symmetric,
            strategy=strategy,
            group_size=group_size,
        )
        # Create non-contiguous tensor via transpose of first two dimensions
        x_base = torch.randn(num_groups, num_rows, group_size)
        x_cpu = x_base.permute(1, 0, 2)
        assert not x_cpu.is_contiguous(), "Test requires non-contiguous tensor"
        # Also make scale non-contiguous
        scale_base = torch.rand(num_groups, num_rows, 1) * 0.01 + 0.001
        scale_cpu = scale_base.permute(1, 0, 2)
        assert not scale_cpu.is_contiguous(), "Test requires non-contiguous scale"
        zero_point_cpu = (
            None
            if symmetric
            else (torch.zeros(num_groups, num_rows, 1) + 3.0).permute(1, 0, 2)
        )
        if zero_point_cpu is not None:
            assert (
                not zero_point_cpu.is_contiguous()
            ), "Test requires non-contiguous zero_point"

    global_scale_cpu = global_scale.clone() if global_scale is not None else None
    q_min_cpu, q_max_cpu = calculate_range(args, torch.device("cpu"))

    x_accel = _to_accel(x_cpu)
    scale_accel = _to_accel(scale_cpu)
    zero_point_accel = _to_accel(zero_point_cpu)
    global_scale_accel = _to_accel(global_scale_cpu)
    q_min_accel, q_max_accel = calculate_range(
        args, torch.accelerator.current_accelerator()
    )

    assert not x_accel.is_contiguous(), "Accelerator tensor should be non-contiguous"

    cpu_out = _quantize(
        x=x_cpu,
        scale=scale_cpu,
        zero_point=zero_point_cpu,
        q_min=q_min_cpu,
        q_max=q_max_cpu,
        args=args,
        global_scale=global_scale_cpu,
    )

    accel_out = _quantize(
        x=x_accel,
        scale=scale_accel,
        zero_point=zero_point_accel,
        q_min=q_min_accel,
        q_max=q_max_accel,
        args=args,
        global_scale=global_scale_accel,
    )

    accel_out_cpu = accel_out.cpu()

    if type == "int":
        atol, rtol = 1.0, 0
    else:
        atol, rtol = 1e-5, 0.15

    assert torch.allclose(cpu_out, accel_out_cpu, atol=atol, rtol=rtol), (
        f"Mismatch between CPU and accelerator paths (non-contiguous): max diff = "
        f"{(cpu_out - accel_out_cpu).abs().max().item()}"
    )


@pytest.mark.parametrize(
    "num_block_rows,num_block_cols,block_structure",
    [
        (16, 16, [128, 128]),
        (2, 16, [128, 128]),
        (44, 16, [128, 128]),
        (16, 44, [128, 128]),
    ],
)
@requires_gpu
def test_quantize_triton_matches_cpu_block_4d(
    num_block_rows, num_block_cols, block_structure
):
    """Verify that the Triton kernel (CUDA) produces identical output
    to the non-Triton (CPU) codepath for _quantize with 4D block quantization.
    """
    num_bits = 8
    type_ = "float"
    symmetric = True

    args = QuantizationArgs(
        num_bits=num_bits,
        type=type_,
        symmetric=symmetric,
        strategy=QuantizationStrategy.BLOCK,
        block_structure=block_structure,
    )

    bh, bw = block_structure
    rows_2d = num_block_rows * bh
    cols_2d = num_block_cols * bw

    x_2d = torch.randn(rows_2d, cols_2d)
    x_cpu = x_2d.view(num_block_rows, bh, num_block_cols, bw).permute(0, 2, 1, 3)

    expected_stride = (bh * cols_2d, bw, cols_2d, 1)
    assert (
        x_cpu.stride() == expected_stride
    ), f"Stride mismatch: got {x_cpu.stride()}, expected {expected_stride}"
    assert not x_cpu.is_contiguous(), "Test requires non-contiguous tensor"

    scale_cpu = torch.rand(num_block_rows, num_block_cols, 1, 1) * 0.01 + 0.001

    q_min_cpu, q_max_cpu = calculate_range(args, torch.device("cpu"))

    x_cuda = x_cpu.cuda()
    scale_cuda = scale_cpu.cuda()
    q_min_cuda, q_max_cuda = calculate_range(args, torch.device("cuda"))

    assert not x_cuda.is_contiguous(), "CUDA tensor should be non-contiguous"
    assert x_cuda.stride() == expected_stride, "CUDA tensor stride should match"

    cpu_out = _quantize(
        x=x_cpu,
        scale=scale_cpu,
        zero_point=None,
        q_min=q_min_cpu,
        q_max=q_max_cpu,
        args=args,
        global_scale=None,
    )

    cuda_out = _quantize(
        x=x_cuda,
        scale=scale_cuda,
        zero_point=None,
        q_min=q_min_cuda,
        q_max=q_max_cuda,
        args=args,
        global_scale=None,
    )

    cuda_out_cpu = cuda_out.cpu()

    # FP8 tolerance
    atol, rtol = 1e-5, 0.15

    assert torch.allclose(
        cpu_out.float(), cuda_out_cpu.float(), atol=atol, rtol=rtol
    ), (
        f"Mismatch between CPU and Triton paths (4D block): max diff = "
        f"{(cpu_out.float() - cuda_out_cpu.float()).abs().max().item()}"
    )


@requires_gpu
@pytest.mark.parametrize(
    "args,x,scale,zero_point,global_scale",
    [
        # int8, tensor strategy, scalar scale
        (
            QuantizationArgs(num_bits=8, type="int", strategy="tensor"),
            torch.randn(256, 512),
            torch.tensor([0.01]),
            None,
            None,
        ),
        # int8, channel strategy, per-row scale
        (
            QuantizationArgs(num_bits=8, type="int", strategy="channel"),
            torch.randn(128, 256),
            torch.rand(128, 1) * 0.01 + 0.001,
            None,
            None,
        ),
        # int8, channel strategy with just one row and column
        (
            QuantizationArgs(num_bits=8, type="int", strategy="channel"),
            torch.randn(1, 1),
            torch.rand(1, 1) * 0.01 + 0.001,
            None,
            None,
        ),
        # int4, group strategy
        (
            QuantizationArgs(num_bits=4, type="int", strategy="group", group_size=128),
            torch.randn(64, 4, 128),
            torch.rand(64, 4, 1) * 0.01 + 0.001,
            None,
            None,
        ),
        # int4, group strategy with just one column and one group
        (
            QuantizationArgs(num_bits=4, type="int", strategy="group", group_size=128),
            torch.randn(1, 1, 128),
            torch.rand(1, 1, 1) * 0.01 + 0.001,
            None,
            None,
        ),
        # fp8, tensor strategy with global_scale (requires SM90+)
        (
            QuantizationArgs(num_bits=8, type="float", strategy="tensor"),
            torch.randn(128, 256),
            torch.tensor([0.01]),
            None,
            torch.tensor([2.0]),
        ),
        # fp8, tensor strategy with just one row and column
        (
            QuantizationArgs(num_bits=8, type="float", strategy="tensor"),
            torch.randn(1, 1),
            torch.tensor([0.01]),
            None,
            torch.tensor([2.0]),
        ),
        # int8, tensor strategy, asymmetric (non-zero zero_point)
        (
            QuantizationArgs(
                num_bits=8, type="int", symmetric=False, strategy="tensor"
            ),
            torch.randn(64, 128),
            torch.tensor([0.005]),
            torch.tensor([3.0]),
            None,
        ),
        # int8, block strategy, strided x mirroring _process_block layout
        # _process_block does reshape(nr, bh, nc, bw).transpose(1,2), producing
        # non-contiguous x_blocks of shape (nr, nc, bh, bw) with swapped strides
        (
            QuantizationArgs(
                num_bits=8, type="int", strategy="block", block_structure=[32, 64]
            ),
            torch.randn(128, 256)
            .reshape(4, 32, 4, 64)
            .transpose(1, 2),  # (4,4,32,64), non-contiguous
            torch.rand(4, 4, 1, 1) * 0.01 + 0.001,
            None,
            None,
        ),
        # int8, block strategy, weight shape is same as block shape
        # there used to be a bug where block quant with one column block failed
        (
            QuantizationArgs(
                num_bits=8, type="int", strategy="block", block_structure=[32, 64]
            ),
            torch.randn(32, 64)
            .reshape(1, 32, 1, 64)
            .transpose(1, 2),  # (1,1,32,64), non-contiguous
            torch.rand(1, 1, 1, 1) * 0.01 + 0.001,
            None,
            None,
        ),
    ],
)
def test_quantize_backends_match(args, x, scale, zero_point, global_scale):
    is_fp8 = args.type == QuantizationType.FLOAT and args.num_bits == 8
    if is_fp8 and not _is_fp8_supported(torch.device("cuda")):
        pytest.skip("FP8 Triton kernel requires SM90+ (Hopper)")

    q_min_cpu, q_max_cpu = calculate_range(args, torch.device("cpu"))
    q_min_cuda, q_max_cuda = calculate_range(args, torch.device("cuda"))

    torch_out = ImplBackend.call(
        "_quantize",
        x=x.cpu(),
        scale=scale.cpu(),
        zero_point=zero_point.cpu() if zero_point is not None else None,
        q_min=q_min_cpu,
        q_max=q_max_cpu,
        args=args,
        global_scale=global_scale.cpu() if global_scale is not None else None,
    )

    triton_out = ImplBackend.call(
        "_quantize_triton",
        x.cuda(),
        scale.cuda(),
        zero_point.cuda() if zero_point is not None else None,
        q_min_cuda,
        q_max_cuda,
        args,
        None,  # dtype
        global_scale.cuda() if global_scale is not None else None,
    ).cpu()

    assert torch_out.shape == triton_out.shape

    if args.type == QuantizationType.INT:
        atol, rtol = 1.0, 0  # allow ±1 for int rounding corner cases
    else:
        atol, rtol = 1e-3, 0.15

    assert torch.allclose(
        torch_out.float(), triton_out.float(), atol=atol, rtol=rtol
    ), f"Max diff: {(torch_out.float() - triton_out.float()).abs().max().item()}"


@requires_gpu(2)
def test_quantize_triton_multi_gpu_device_context():
    """
    Verify that the Triton quantize kernel works correctly when tensors are on
    a non-default GPU device (e.g., cuda:1 while current device is cuda:0).
    """
    from compressed_tensors.quantization.lifecycle.forward_helpers import (
        _quantize_triton,
    )
    from compressed_tensors.quantization.quant_args import (
        QuantizationArgs,
        QuantizationStrategy,
    )
    from compressed_tensors.quantization.utils.helpers import calculate_range

    # Ensure current device is cuda:0
    torch.accelerator.set_device_index(0)
    assert (
        torch.accelerator.current_device_index() == 0
    ), "Test requires cuda:0 as current device"
    # Create all tensors on cuda:1 (NOT the current device)
    target_device = torch.device("cuda:1")
    num_rows = 512
    num_cols = 1024
    args = QuantizationArgs(
        num_bits=8,
        type="int",
        symmetric=True,
        strategy=QuantizationStrategy.TENSOR,
    )
    x = torch.randn(num_rows, num_cols, device=target_device, dtype=torch.bfloat16)
    scale = torch.rand(1, device=target_device) * 0.01 + 0.001
    q_min, q_max = calculate_range(args, target_device)
    result = _quantize_triton(
        x=x,
        scale=scale,
        zero_point=None,
        q_min=q_min,
        q_max=q_max,
        args=args,
        dtype=None,
        global_scale=None,
    )
    # Verify the result is on the correct device
    assert (
        result.device == target_device
    ), f"Result should be on {target_device}, got {result.device}"
    assert result.shape == x.shape, f"Shape mismatch: {result.shape} vs {x.shape}"
    # Verify current device is still cuda:0 (context manager shouldn't change it)
    assert (
        torch.accelerator.current_device_index() == 0
    ), "Current device should still be cuda:0 after kernel execution"


def test_calculate_range_memoized_on_field_values():
    """calculate_range is memoized on (type, num_bits, device), not on
    QuantizationArgs identity, so equal args constructed separately share
    one cached result."""
    device = torch.device("cpu")
    args_a = QuantizationArgs(num_bits=4, type="int", symmetric=True)
    args_b = QuantizationArgs(num_bits=4, type="int", symmetric=True)

    q_min_a, q_max_a = calculate_range(args_a, device)
    q_min_b, q_max_b = calculate_range(args_b, device)

    assert q_min_a is q_min_b
    assert q_max_a is q_max_b
    assert q_min_a.item() == -8.0
    assert q_max_a.item() == 7.0

    # distinct field values map to distinct cache entries
    q_min_8, q_max_8 = calculate_range(QuantizationArgs(num_bits=8, type="int"), device)
    assert q_min_8.item() == -128.0
    assert q_max_8.item() == 127.0


@pytest.mark.parametrize(
    "input_args,weight_args,global_scale",
    [
        pytest.param(
            QuantizationArgs(
                num_bits=8,
                type="float",
                strategy=QuantizationStrategy.GROUP,
                group_size=128,
                symmetric=True,
                dynamic=True,
            ),
            QuantizationArgs(
                num_bits=8,
                type="int",
                strategy=QuantizationStrategy.TENSOR,
                symmetric=True,
            ),
            None,
            id="fp8_group128_dynamic",
        ),
        pytest.param(
            QuantizationArgs(
                num_bits=8,
                type="int",
                strategy=QuantizationStrategy.TOKEN,
                symmetric=True,
                dynamic=True,
            ),
            QuantizationArgs(
                num_bits=8,
                type="int",
                strategy=QuantizationStrategy.TENSOR,
                symmetric=True,
            ),
            None,
            id="int8_token_dynamic",
        ),
        pytest.param(
            QuantizationArgs(
                num_bits=8,
                type="int",
                strategy=QuantizationStrategy.TENSOR,
                symmetric=True,
                dynamic=False,
            ),
            QuantizationArgs(
                num_bits=8,
                type="int",
                strategy=QuantizationStrategy.TENSOR,
                symmetric=True,
            ),
            None,
            id="int8_tensor_static",
        ),
        pytest.param(
            QuantizationArgs(
                num_bits=4,
                type="float",
                strategy=QuantizationStrategy.TENSOR_GROUP,
                group_size=16,
                symmetric=True,
                dynamic=DynamicType.LOCAL,
                scale_dtype=torch.float8_e4m3fn,
            ),
            QuantizationArgs(
                num_bits=8,
                type="int",
                strategy=QuantizationStrategy.TENSOR,
                symmetric=True,
            ),
            torch.tensor([1.0]),
            id="fp4_tensor_group_local_dynamic",
        ),
    ],
)
def test_fake_quantize_ste_chained_linear_input_activations(
    create_quantization_scheme,
    mock_per_tensor_calibration,
    input_args,
    weight_args,
    global_scale,
):
    """
    Gradients must flow through activation QDQ via STE across chained Linear layers
    (e.g. during QAT/QAD replay) while keeping weight quantization on `weight.data`
    working cleanly without double-STE or autograd errors.
    """
    torch.manual_seed(0)
    layer1 = Linear(128, 128, bias=False)
    layer2 = Linear(128, 128, bias=False)

    scheme = create_quantization_scheme(
        targets=["Linear"],
        weights=weight_args,
        input_activations=input_args,
    )

    x = torch.randn(4, 128, requires_grad=True)
    for layer in (layer1, layer2):
        initialize_module_for_quantization(layer, scheme)
        layer.quantization_status = QuantizationStatus.CALIBRATION
        mock_per_tensor_calibration(layer, "weight", value=layer.weight.data)
        if not input_args.dynamic:
            mock_per_tensor_calibration(layer, "input", value=x.detach())
        if global_scale is not None:
            layer.input_global_scale.data.copy_(global_scale)

    # Capture quantized inputs/weights for exact analytical STE reference
    with torch.no_grad():
        x_q = forward_quantize(layer1, x.detach(), "input", input_args)
        w1_q = forward_quantize(layer1, layer1.weight.data, "weight", weight_args)
        h_pre = torch.nn.functional.linear(x_q, w1_q)
        h = torch.relu(h_pre)
        h_q = forward_quantize(layer2, h, "input", input_args)
        w2_q = forward_quantize(layer2, layer2.weight.data, "weight", weight_args)

    out = layer2(torch.relu(layer1(x)))
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    assert layer2.weight.grad is not None
    assert layer1.weight.grad is not None
    assert x.grad is not None
    assert torch.isfinite(layer1.weight.grad).all()
    assert torch.isfinite(layer2.weight.grad).all()
    assert torch.isfinite(x.grad).all()
    assert layer1.weight.grad.abs().sum() > 0
    assert x.grad.abs().sum() > 0

    # Exact STE backward check: dL/dh = grad_out @ W2_q, masked by ReLU
    expected_w2_grad = grad_out.t() @ h_q
    expected_dh = grad_out @ w2_q
    expected_dh_pre = expected_dh * (h_pre > 0).to(expected_dh.dtype)
    expected_w1_grad = expected_dh_pre.t() @ x_q
    expected_x_grad = expected_dh_pre @ w1_q

    assert torch.allclose(layer2.weight.grad, expected_w2_grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(layer1.weight.grad, expected_w1_grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x.grad, expected_x_grad, atol=1e-5, rtol=1e-5)


def test_fake_quantize_ste_residual_mlp_block(
    create_quantization_scheme, mock_per_tensor_calibration
):
    """
    In a residual MLP block `y = x + l2(relu(l1(x)))` with quantized weights and
    input activations, l1.weight must receive exact STE gradients from l2.
    """
    torch.manual_seed(42)
    l1 = Linear(128, 128, bias=False)
    l2 = Linear(128, 128, bias=False)
    scheme = create_quantization_scheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=8, type="int", strategy=QuantizationStrategy.TENSOR, symmetric=True
        ),
        input_activations=QuantizationArgs(
            num_bits=8,
            type="float",
            strategy=QuantizationStrategy.GROUP,
            group_size=128,
            symmetric=True,
            dynamic=True,
        ),
    )
    for layer in (l1, l2):
        initialize_module_for_quantization(layer, scheme)
        layer.quantization_status = QuantizationStatus.CALIBRATION
        mock_per_tensor_calibration(layer, "weight", value=layer.weight.data)

    x = torch.randn(3, 128, requires_grad=True)
    with torch.no_grad():
        x_q = forward_quantize(l1, x.detach(), "input", scheme.input_activations)
        w1_q = forward_quantize(l1, l1.weight.data, "weight", scheme.weights)
        h_pre = torch.nn.functional.linear(x_q, w1_q)
        w2_q = forward_quantize(l2, l2.weight.data, "weight", scheme.weights)

    y = x + l2(torch.relu(l1(x)))
    dy = torch.randn_like(y)
    y.backward(dy)

    assert l1.weight.grad is not None
    expected_dh = dy @ w2_q
    expected_l1_grad = (expected_dh * (h_pre > 0).to(expected_dh.dtype)).t() @ x_q
    assert torch.allclose(l1.weight.grad, expected_l1_grad, atol=1e-5, rtol=1e-5)


def test_fake_quantize_ste_output_activations(
    create_quantization_scheme, mock_per_tensor_calibration
):
    """
    Quantizing output_activations (alone or with weights + input_activations) must
    preserve requires_grad, support subsequent in-place ops (e.g. relu_), and
    propagate STE gradients to weights and inputs.
    """
    torch.manual_seed(7)
    layer = Linear(32, 32, bias=False)
    scheme = create_quantization_scheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=8, type="int", strategy=QuantizationStrategy.TENSOR, symmetric=True
        ),
        input_activations=QuantizationArgs(
            num_bits=8, type="int", strategy=QuantizationStrategy.TENSOR, symmetric=True
        ),
        output_activations=QuantizationArgs(
            num_bits=8, type="int", strategy=QuantizationStrategy.TENSOR, symmetric=True
        ),
    )
    initialize_module_for_quantization(layer, scheme)
    layer.quantization_status = QuantizationStatus.CALIBRATION

    x = torch.randn(4, 32, requires_grad=True)
    mock_per_tensor_calibration(layer, "weight", value=layer.weight.data)
    mock_per_tensor_calibration(layer, "input", value=x.detach())
    with torch.no_grad():
        sample_out = torch.nn.functional.linear(x.detach(), layer.weight.data)
    mock_per_tensor_calibration(layer, "output", value=sample_out)

    y = layer(x)
    assert y.requires_grad is True
    assert y.grad_fn is not None

    # In-place op after fake_quantize must not trigger autograd view+inplace error
    y_act = torch.relu_(y)
    y_act.sum().backward()

    assert layer.weight.grad is not None
    assert x.grad is not None
    assert torch.isfinite(layer.weight.grad).all()
    assert torch.isfinite(x.grad).all()
    assert layer.weight.grad.abs().sum() > 0
    assert x.grad.abs().sum() > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale_dtype", [None, torch.float32])
def test_fake_quantize_ste_bit_exact_and_dtype_preserving(dtype, scale_dtype):
    """
    STE fake_quantize must return a tensor bit-identical (`torch.equal`) to
    `_process_quantization` across float32/float16/bfloat16 (avoiding BF16
    `x + (q - x).detach()` cancellation drift) and preserve `x.dtype` on `x.grad`.
    """
    torch.manual_seed(123)
    args = QuantizationArgs(
        num_bits=8, type="int", strategy=QuantizationStrategy.TENSOR, symmetric=True
    )
    x = torch.randn(8, 16, dtype=dtype, requires_grad=True)
    scale = torch.tensor([0.037], dtype=scale_dtype or dtype)
    zero_point = torch.zeros(1, dtype=scale.dtype)

    expected_q = _process_quantization(
        x=x,
        scale=scale,
        zero_point=zero_point,
        args=args,
        do_quantize=True,
        do_dequantize=True,
    )
    out = fake_quantize(x=x, scale=scale, zero_point=zero_point, args=args)

    assert out.requires_grad is True
    assert out.grad_fn is not None
    assert torch.equal(out, expected_q)

    upstream = torch.randn_like(out)
    out.backward(upstream)
    assert x.grad is not None
    assert x.grad.dtype == dtype
    assert torch.equal(x.grad, upstream.to(dtype))


def test_fake_quantize_ste_zero_overhead_no_grad_and_detached_inputs():
    """
    Under torch.no_grad() or torch.inference_mode(), or when x.requires_grad is False,
    fake_quantize must bypass STE and return a detached tensor with grad_fn is None.
    """
    args = QuantizationArgs(
        num_bits=8, type="float", strategy=QuantizationStrategy.TENSOR, symmetric=True
    )
    scale = torch.tensor([0.05])
    zero_point = torch.zeros(1)

    x_grad = torch.randn(4, 8, requires_grad=True)
    with torch.no_grad():
        out_no_grad = fake_quantize(x_grad, scale, zero_point, args)
    assert out_no_grad.requires_grad is False
    assert out_no_grad.grad_fn is None

    with torch.inference_mode():
        out_infer = fake_quantize(x_grad, scale, zero_point, args)
    assert out_infer.requires_grad is False
    assert out_infer.grad_fn is None

    x_no_grad = torch.randn(4, 8, requires_grad=False)
    with torch.enable_grad():
        out_detached = fake_quantize(x_no_grad, scale, zero_point, args)
    assert out_detached.requires_grad is False
    assert out_detached.grad_fn is None


def test_fake_quantize_ste_torch_compile(
    create_quantization_scheme, mock_per_tensor_calibration
):
    """
    torch.compile(..., backend='aot_eager') must trace forward and STE backward
    cleanly through quantized Linear layers with activation QDQ enabled.
    """
    torch.manual_seed(99)

    class TwoLayerMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = Linear(128, 128, bias=False)
            self.l2 = Linear(128, 128, bias=False)

        def forward(self, x):
            return self.l2(torch.relu(self.l1(x)))

    scheme = create_quantization_scheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=8, type="int", strategy=QuantizationStrategy.TENSOR, symmetric=True
        ),
        input_activations=QuantizationArgs(
            num_bits=8,
            type="float",
            strategy=QuantizationStrategy.GROUP,
            group_size=128,
            symmetric=True,
            dynamic=True,
        ),
        output_activations=QuantizationArgs(
            num_bits=8,
            type="float",
            strategy=QuantizationStrategy.GROUP,
            group_size=128,
            symmetric=True,
            dynamic=True,
        ),
    )

    eager_model = TwoLayerMLP()
    compiled_model = TwoLayerMLP()
    compiled_model.load_state_dict(eager_model.state_dict())

    for model in (eager_model, compiled_model):
        for layer in (model.l1, model.l2):
            initialize_module_for_quantization(layer, scheme)
            layer.quantization_status = QuantizationStatus.CALIBRATION
            mock_per_tensor_calibration(layer, "weight", value=layer.weight.data)

    compiled_fn = torch.compile(compiled_model, backend="aot_eager")

    x_eager = torch.randn(4, 128, requires_grad=True)
    x_compiled = x_eager.detach().clone().requires_grad_(True)

    y_eager = eager_model(x_eager)
    y_compiled = compiled_fn(x_compiled)
    assert torch.allclose(y_compiled, y_eager, atol=1e-5, rtol=1e-5)

    grad_out = torch.randn_like(y_eager)
    y_eager.backward(grad_out)
    y_compiled.backward(grad_out)

    assert compiled_model.l1.weight.grad is not None
    assert compiled_model.l2.weight.grad is not None
    assert x_compiled.grad is not None
    assert torch.allclose(
        compiled_model.l1.weight.grad, eager_model.l1.weight.grad, atol=1e-5, rtol=1e-5
    )
    assert torch.allclose(
        compiled_model.l2.weight.grad, eager_model.l2.weight.grad, atol=1e-5, rtol=1e-5
    )
    assert torch.allclose(x_compiled.grad, x_eager.grad, atol=1e-5, rtol=1e-5)
