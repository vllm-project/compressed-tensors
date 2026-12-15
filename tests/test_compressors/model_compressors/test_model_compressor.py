# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from compressed_tensors import ModelCompressor, compress_module
from compressed_tensors.config import CompressionFormat
from compressed_tensors.offload import offload_module
from compressed_tensors.offload.module import unwrap_offload_forward
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationConfig,
    QuantizationScheme,
    QuantizationStatus,
    apply_quantization_config,
    initialize_module_for_quantization,
    preset_name_to_scheme,
)
from compressed_tensors.transform import TransformConfig
from tests.test_offload.conftest import torchrun
from tests.testing_utils import requires_gpu


class DummyLinear(nn.Module):
    """Simple linear module for testing."""

    def __init__(self, in_features=10, out_features=10):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x):
        return self.linear(x)


class TwoLayerModel(nn.Module):
    """Model with two linear layers for testing."""

    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(10, 10, bias=False)
        self.layer2 = nn.Linear(10, 10, bias=False)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return x


def create_quantization_config(
    bits=8, type="int", strategy="tensor", format="int-quantized"
):
    """Helper to create a QuantizationConfig for testing."""
    config_dict = {
        "format": format,
        "global_compression_ratio": 1.0,
        "quant_method": "compressed-tensors",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": bits,
                    "strategy": strategy,
                    "symmetric": True,
                    "type": type,
                },
            }
        },
    }
    return QuantizationConfig.model_validate(config_dict)


def create_quantization_scheme(
    bits=8, type="int", strategy="tensor", format=None, with_input_activations=False
):
    """Helper to create a QuantizationScheme for testing."""
    input_activations = None
    if with_input_activations:
        input_activations = QuantizationArgs(
            num_bits=bits,
            strategy=strategy,
            symmetric=True,
            type=type,
        )

    return QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=bits,
            strategy=strategy,
            symmetric=True,
            type=type,
        ),
        input_activations=input_activations,
        format=format,
    )


class TestModelCompressorCompression:
    """Test compression and decompression functionality."""

    @pytest.mark.parametrize("scheme_name", ["W8A16", "MXFP4A16"])
    @pytest.mark.parametrize("already_decompressed", [False, True])
    @pytest.mark.parametrize("offload_device", ["cpu", "disk"])
    @torch.no_grad()
    def test_decompress_model_can_clear_quantization_metadata(
        self, tmp_path, scheme_name, already_decompressed, offload_device
    ):
        model = nn.Sequential(nn.Linear(128, 8, bias=False))
        layer = model[0]
        initialize_module_for_quantization(
            layer, preset_name_to_scheme(scheme_name, targets=["Linear"])
        )
        layer.weight.fill_(0.25)
        layer.weight_scale.fill_(0.125)
        if hasattr(layer, "weight_zero_point"):
            layer.weight_zero_point.zero_()
        layer.quantization_status = QuantizationStatus.FROZEN
        compressor = ModelCompressor.from_pretrained_model(model)
        compressor.compress_model(model)
        offload_module(
            layer,
            onload_device="cpu",
            offload_device=offload_device,
            **({"offload_dir": tmp_path} if offload_device == "disk" else {}),
        )
        if already_decompressed:
            compressor.decompress_model(model)
            assert layer.quantization_status == QuantizationStatus.DECOMPRESSED

        compressor.decompress_model(model, leave_decompressed=False)

        assert set(layer.state_dict()) == {"weight"}
        assert not hasattr(layer, "quantization_scheme")
        assert not hasattr(layer, "quantization_status")
        with unwrap_offload_forward(layer):
            assert not hasattr(layer.forward, "__wrapped__")
        assert not hasattr(model, "ct_decompress_hook")
        assert compressor.quantization_config is None
        torch.testing.assert_close(layer.weight, torch.full_like(layer.weight, 0.25))
        inputs = torch.ones(2, 128, dtype=layer.weight.dtype)
        torch.testing.assert_close(
            model(inputs), torch.full((2, 8), 32.0, dtype=inputs.dtype)
        )
        compressor.decompress_model(model, leave_decompressed=False)
        assert set(layer.state_dict()) == {"weight"}

    @pytest.mark.parametrize(
        "unpacked_status",
        [
            QuantizationStatus.INITIALIZED,
            QuantizationStatus.FROZEN,
            QuantizationStatus.DECOMPRESSED,
        ],
    )
    @torch.no_grad()
    def test_decompress_model_clears_mixed_quantization_metadata(self, unpacked_status):
        model = TwoLayerModel()
        apply_quantization_config(model, create_quantization_config(bits=4))
        for layer in (model.layer1, model.layer2):
            layer.weight.fill_(0.25)
            layer.weight_scale.fill_(0.125)
            layer.weight_zero_point.zero_()
        model.layer2.quantization_status = unpacked_status
        expected = model.layer2.weight.clone()
        compress_module(model.layer1)
        compressor = ModelCompressor.from_pretrained_model(model)

        compressor.decompress_model(model, leave_decompressed=False)

        for layer in (model.layer1, model.layer2):
            assert set(layer.state_dict()) == {"weight"}
            assert not hasattr(layer, "quantization_scheme")
            assert not hasattr(layer, "quantization_status")
            with unwrap_offload_forward(layer):
                assert not hasattr(layer.forward, "__wrapped__")
        torch.testing.assert_close(model.layer2.weight, expected, rtol=0, atol=0)
        assert compressor.quantization_config is None

    @pytest.mark.parametrize("trigger", ["explicit", "forward"])
    @pytest.mark.parametrize(
        "unpacked_status", [QuantizationStatus.FROZEN, QuantizationStatus.DECOMPRESSED]
    )
    @pytest.mark.parametrize(
        "bits,quant_type,format",
        [
            (4, "int", "pack-quantized"),
            (8, "int", "int-quantized"),
            (8, "float", "float-quantized"),
        ],
    )
    @torch.no_grad()
    def test_decompress_mixed_model(
        self, trigger, unpacked_status, bits, quant_type, format
    ):
        model = TwoLayerModel()
        config = create_quantization_config(
            bits=bits, type=quant_type, strategy="channel", format=format
        )
        apply_quantization_config(model, config)
        for layer in (model.layer1, model.layer2):
            layer.weight.fill_(0.25)
            layer.weight_scale.fill_(0.125)
            layer.weight_zero_point.zero_()
            layer.quantization_status = QuantizationStatus.FROZEN
        model.layer2.quantization_status = unpacked_status
        expected_packed_weight = model.layer1.weight.clone()
        expected_unpacked = {
            name: tensor.clone() for name, tensor in model.layer2.state_dict().items()
        }
        compress_module(model.layer1, format=format)
        compressor = ModelCompressor.from_pretrained_model(model)
        compressor.add_decompress_hook(model)

        if trigger == "forward":
            assert torch.isfinite(model(torch.ones(1, 10))).all()
        else:
            compressor.decompress_model(model)

        assert model.layer1.quantization_status == QuantizationStatus.DECOMPRESSED
        torch.testing.assert_close(
            model.layer1.weight, expected_packed_weight, rtol=0, atol=0
        )
        assert model.layer2.quantization_status == unpacked_status
        torch.testing.assert_close(
            model.layer2.state_dict(), expected_unpacked, rtol=0, atol=0
        )
        assert not hasattr(model, "ct_decompress_hook")

        # Repeated decompression must preserve the now-unpacked layers too.
        compressor.decompress_model(model)
        torch.testing.assert_close(
            model.layer1.weight, expected_packed_weight, rtol=0, atol=0
        )
        torch.testing.assert_close(
            model.layer2.state_dict(), expected_unpacked, rtol=0, atol=0
        )

    def test_compress_model_basic(self):
        """Test basic model compression."""
        model = DummyLinear()
        # Use pack-quantized format (requires 4 or 8 bits, int type,
        # no input activations)
        scheme = create_quantization_scheme(bits=4, type="int", strategy="channel")
        model.linear.quantization_scheme = scheme
        model.linear.quantization_status = QuantizationStatus.FROZEN
        # Set up quantization parameters
        model.linear.weight_scale = nn.Parameter(
            torch.ones(model.linear.weight.shape[0], 1) * 0.01
        )
        model.linear.weight_zero_point = nn.Parameter(
            torch.zeros(model.linear.weight.shape[0], 1, dtype=torch.int32),
            requires_grad=False,
        )

        q_config = create_quantization_config(bits=4, format="pack-quantized")
        compressor = ModelCompressor(quantization_config=q_config)

        compressor.compress_model(model)

        # Weight should be packed into int32
        assert hasattr(model.linear, "weight_packed")
        assert model.linear.weight_packed.dtype == torch.int32
        assert hasattr(model, "ct_decompress_hook")

    def test_compress_model_skips_non_quantized_modules(self):
        """Test that modules without quantization_scheme are skipped."""
        model = TwoLayerModel()
        # Only quantize layer1
        scheme = create_quantization_scheme(bits=4, type="int", strategy="channel")
        model.layer1.quantization_scheme = scheme
        model.layer1.quantization_status = QuantizationStatus.FROZEN
        model.layer1.weight_scale = nn.Parameter(
            torch.ones(model.layer1.weight.shape[0], 1) * 0.01
        )
        # Use .int() instead of dtype=torch.int32 to avoid Parameter issues
        model.layer1.weight_zero_point = nn.Parameter(
            torch.zeros(model.layer1.weight.shape[0], 1).int(), requires_grad=False
        )

        q_config = create_quantization_config(bits=4, format="pack-quantized")
        compressor = ModelCompressor(quantization_config=q_config)

        layer2_original_dtype = model.layer2.weight.dtype
        compressor.compress_model(model)

        # layer1 should be compressed
        assert hasattr(model.layer1, "weight_packed")
        # layer2 should remain unchanged
        assert model.layer2.weight.dtype == layer2_original_dtype

    def test_compress_decompress_roundtrip(self):
        """Test that compress then decompress recovers original weights."""
        model = DummyLinear()
        scheme = create_quantization_scheme(bits=4, type="int", strategy="channel")
        model.linear.quantization_scheme = scheme
        model.linear.quantization_status = QuantizationStatus.FROZEN
        model.linear.weight_scale = nn.Parameter(
            torch.ones(model.linear.weight.shape[0], 1) * 0.01
        )
        model.linear.weight_zero_point = nn.Parameter(
            torch.zeros(model.linear.weight.shape[0], 1, dtype=torch.int32),
            requires_grad=False,
        )

        q_config = create_quantization_config(bits=4, format="pack-quantized")
        compressor = ModelCompressor(quantization_config=q_config)

        original_weight = model.linear.weight.data.clone()
        compressor.compress_model(model)
        compressor.decompress_model(model)

        # After decompression, weight should be back to float
        assert model.linear.weight.dtype == torch.float32
        # Values should be close (within quantization error for 4-bit)
        diff = torch.abs(original_weight - model.linear.weight.data)
        assert torch.max(diff) < 1.0  # Reasonable threshold for 4-bit quantization

    def test_decompress_hook_triggers_on_forward(self):
        """Test that the decompress hook is triggered on forward pass."""
        model = DummyLinear()
        scheme = create_quantization_scheme(bits=4, type="int", strategy="channel")
        model.linear.quantization_scheme = scheme
        model.linear.quantization_status = QuantizationStatus.FROZEN
        model.linear.weight_scale = nn.Parameter(
            torch.ones(model.linear.weight.shape[0], 1) * 0.01
        )
        model.linear.weight_zero_point = nn.Parameter(
            torch.zeros(model.linear.weight.shape[0], 1, dtype=torch.int32),
            requires_grad=False,
        )

        q_config = create_quantization_config(bits=4, format="pack-quantized")
        compressor = ModelCompressor(quantization_config=q_config)

        compressor.compress_model(model)
        assert hasattr(model.linear, "weight_packed")
        assert hasattr(model, "ct_decompress_hook")

        # Forward pass should trigger decompression
        x = torch.randn(2, 10)
        _ = model(x)

        # After forward, weight should be decompressed
        assert model.linear.weight.dtype == torch.float32
        assert not hasattr(model.linear, "weight_packed")

    @pytest.mark.parametrize("scheme", ["W4A16", "FP8"])
    def test_compress_model_twice_decompresses_once(self, scheme):
        """Test that compressing again (e.g. a second save) keeps a single hook."""

        def make_model():
            torch.manual_seed(0)
            model = nn.Sequential(nn.Linear(128, 64, bias=False))
            config = QuantizationConfig(config_groups={scheme: ["Linear"]})
            apply_quantization_config(model, config)
            weight = model[0].weight
            if scheme == "FP8":
                scale = weight.abs().amax(dim=-1, keepdim=True) / 448.0
            else:
                scale = weight.abs().unflatten(-1, (-1, 128)).amax(dim=-1) / 7.0
            model[0].weight_scale.data = scale
            return model

        expected = make_model()
        compressor = ModelCompressor.from_pretrained_model(expected)
        compressor.compress_model(expected)
        compressor.decompress_model(expected)

        model = make_model()
        compressor = ModelCompressor.from_pretrained_model(model)
        compressor.compress_model(model)
        compressor.compress_model(model, skip_compressed=True)
        assert len(model._forward_pre_hooks) == 1

        x = torch.randn(2, 128)
        for _ in range(3):
            _ = model(x)
            assert torch.equal(model[0].weight, expected[0].weight)

        assert len(model._forward_pre_hooks) == 0
        assert not hasattr(model, "ct_decompress_hook")

    def test_compress_model_updates_format_in_config(self):
        """Test that from_pretrained_model infers and sets the format correctly."""
        model = DummyLinear()
        scheme = create_quantization_scheme(bits=4, type="int", strategy="channel")
        model.linear.quantization_scheme = scheme
        model.linear.quantization_status = QuantizationStatus.FROZEN
        model.linear.weight_scale = nn.Parameter(
            torch.ones(model.linear.weight.shape[0], 1) * 0.01
        )
        model.linear.weight_zero_point = nn.Parameter(
            torch.zeros(model.linear.weight.shape[0], 1, dtype=torch.int32),
            requires_grad=False,
        )

        # Use from_pretrained_model which infers the format
        compressor = ModelCompressor.from_pretrained_model(model)

        # Format should be inferred as pack-quantized
        assert compressor.quantization_config.format == CompressionFormat.pack_quantized


class TestModelCompressorConfigUpdate:
    """Test config file update functionality."""

    def test_update_config_creates_file(self):
        """Test that update_config creates config.json if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            q_config = create_quantization_config()
            compressor = ModelCompressor(quantization_config=q_config)

            compressor.update_config(tmpdir)

            config_path = Path(tmpdir) / "config.json"
            assert config_path.exists()

            with open(config_path, "r") as f:
                config_data = json.load(f)

            assert "quantization_config" in config_data
            assert (
                config_data["quantization_config"]["quant_method"]
                == "compressed-tensors"
            )

    def test_update_config_preserves_existing_data(self):
        """Test that update_config preserves existing config data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.json"
            existing_data = {"model_type": "test", "hidden_size": 768}
            with open(config_path, "w") as f:
                json.dump(existing_data, f)

            q_config = create_quantization_config()
            compressor = ModelCompressor(quantization_config=q_config)
            compressor.update_config(tmpdir)

            with open(config_path, "r") as f:
                config_data = json.load(f)

            # Original data should be preserved
            assert config_data["model_type"] == "test"
            assert config_data["hidden_size"] == 768
            # New data should be added
            assert "quantization_config" in config_data

    def test_update_config_with_transform_config(self):
        """Test that update_config includes transform_config."""
        from compressed_tensors.transform import TransformArgs, TransformScheme

        with tempfile.TemporaryDirectory() as tmpdir:
            q_config = create_quantization_config()
            t_config = TransformConfig(
                config_groups={
                    "group_0": TransformScheme(
                        type="hadamard",
                        apply=[
                            TransformArgs(targets=["Linear"], location="weight_input")
                        ],
                    )
                }
            )
            compressor = ModelCompressor(
                quantization_config=q_config, transform_config=t_config
            )

            compressor.update_config(tmpdir)

            config_path = Path(tmpdir) / "config.json"
            with open(config_path, "r") as f:
                config_data = json.load(f)

            assert "quantization_config" in config_data
            assert "transform_config" in config_data["quantization_config"]

    def test_update_config_no_configs(self):
        """Test that update_config does nothing when no configs are present."""
        with tempfile.TemporaryDirectory() as tmpdir:
            compressor = ModelCompressor()
            compressor.update_config(tmpdir)

            config_path = Path(tmpdir) / "config.json"
            # Should not create file if no configs
            assert not config_path.exists()

    def test_update_config_includes_version(self):
        """Test that update_config includes compression version."""
        import compressed_tensors

        with tempfile.TemporaryDirectory() as tmpdir:
            q_config = create_quantization_config()
            compressor = ModelCompressor(quantization_config=q_config)
            compressor.update_config(tmpdir)

            config_path = Path(tmpdir) / "config.json"
            with open(config_path, "r") as f:
                config_data = json.load(f)

            assert "quantization_config" in config_data
            # The version field is added by update_config
            qc = config_data["quantization_config"]
            assert "version" in qc, f"Keys in qc: {qc.keys()}"
            assert qc["version"] == compressed_tensors.__version__


class TestModelCompressorEdgeCases:
    """Test edge cases and error handling."""

    def test_compress_model_infers_format(self):
        """Test that compression infers format when not set on scheme."""
        model = DummyLinear()
        scheme = QuantizationScheme(
            targets=["Linear"],
            weights=QuantizationArgs(
                num_bits=4, type="int", strategy="channel", symmetric=True
            ),
        )
        # No format set - will be inferred
        model.linear.quantization_scheme = scheme
        model.linear.quantization_status = QuantizationStatus.FROZEN
        model.linear.weight_scale = nn.Parameter(
            torch.ones(model.linear.weight.shape[0], 1) * 0.01
        )
        model.linear.weight_zero_point = nn.Parameter(
            torch.zeros(model.linear.weight.shape[0], 1, dtype=torch.int32),
            requires_grad=False,
        )

        q_config = create_quantization_config(bits=4)
        compressor = ModelCompressor(quantization_config=q_config)
        compressor.compress_model(model)

        # Format should be inferred and set
        assert model.linear.quantization_scheme.format is not None
        assert hasattr(model.linear, "weight_packed")

    def test_compress_model_linear_subclass(self):
        """Test that a Linear subclass compresses and decompresses like nn.Linear."""

        class LinearSubclass(nn.Linear):
            pass

        state_dicts = {}
        for linear_cls in (nn.Linear, LinearSubclass):
            torch.manual_seed(0)
            model = nn.Sequential(linear_cls(128, 64, bias=False))
            apply_quantization_config(
                model, QuantizationConfig(config_groups={"W4A16": ["Linear"]})
            )
            model[0].weight_scale.data.fill_(0.01)
            compressor = ModelCompressor.from_pretrained_model(model)
            compressor.compress_model(model)
            assert compressor.quantization_config.format == "pack-quantized"
            compressed = model.state_dict()
            compressor.decompress_model(model)
            state_dicts[linear_cls] = (compressed, model.state_dict())

        for expected, actual in zip(
            state_dicts[nn.Linear], state_dicts[LinearSubclass]
        ):
            assert actual.keys() == expected.keys()
            for key in expected:
                assert torch.equal(actual[key], expected[key])
        assert "0.weight_packed" in state_dicts[LinearSubclass][0]
        assert "0.weight" in state_dicts[LinearSubclass][1]

    def test_empty_model(self):
        """Test compression of a model with no quantized modules."""
        model = nn.Sequential()
        q_config = create_quantization_config()
        compressor = ModelCompressor(quantization_config=q_config)

        # Should not raise, just do nothing
        compressor.compress_model(model)
        compressor.decompress_model(model)

    def test_model_with_no_quantization_scheme(self):
        """Test that modules without quantization_scheme are skipped."""
        model = TwoLayerModel()
        # Don't add quantization_scheme to either layer

        q_config = create_quantization_config()
        compressor = ModelCompressor(quantization_config=q_config)

        original_dtype = model.layer1.weight.dtype
        compressor.compress_model(model)

        # Should skip all modules
        assert model.layer1.weight.dtype == original_dtype
        assert model.layer2.weight.dtype == original_dtype


@pytest.mark.unit
@requires_gpu(2)
@torchrun(world_size=2, init_dist=True)
def test_compress_model_distributed():
    """Test that model compression works in a distributed environment."""
    # Create model on each rank
    model = DummyLinear()
    scheme = create_quantization_scheme(bits=4, type="int", strategy="channel")
    model.linear.quantization_scheme = scheme
    model.linear.quantization_status = QuantizationStatus.FROZEN
    model.linear.weight_scale = nn.Parameter(
        torch.ones(model.linear.weight.shape[0], 1) * 0.01
    )
    model.linear.weight_zero_point = nn.Parameter(
        torch.zeros(model.linear.weight.shape[0], 1, dtype=torch.int32),
        requires_grad=False,
    )

    # Move model to GPU
    rank = dist.get_rank()
    device = torch.device(f"cuda:{rank}")
    model = model.to(device)

    # Compress on each rank
    q_config = create_quantization_config(bits=4, format="pack-quantized")
    compressor = ModelCompressor(quantization_config=q_config)
    compressor.compress_model(model)

    # Verify compression happened on each rank
    assert hasattr(model.linear, "weight_packed")
    assert model.linear.weight_packed.dtype == torch.int32
    assert hasattr(model, "ct_decompress_hook")

    # Ensure all ranks complete
    dist.barrier()


@pytest.mark.unit
@requires_gpu(2)
@torchrun(world_size=2, init_dist=True)
def test_decompress_hook_distributed():
    """Test that decompression hook works in distributed forward passes."""
    model = DummyLinear()
    scheme = create_quantization_scheme(bits=4, type="int", strategy="channel")
    model.linear.quantization_scheme = scheme
    model.linear.quantization_status = QuantizationStatus.FROZEN
    model.linear.weight_scale = nn.Parameter(
        torch.ones(model.linear.weight.shape[0], 1) * 0.01
    )
    model.linear.weight_zero_point = nn.Parameter(
        torch.zeros(model.linear.weight.shape[0], 1, dtype=torch.int32),
        requires_grad=False,
    )

    # Move model to GPU
    rank = dist.get_rank()
    device = torch.device(f"cuda:{rank}")
    model = model.to(device)

    q_config = create_quantization_config(bits=4, format="pack-quantized")
    compressor = ModelCompressor(quantization_config=q_config)

    compressor.compress_model(model)
    assert hasattr(model.linear, "weight_packed")

    if dist.get_rank() == 0:
        # Forward pass should trigger decompression
        x = torch.randn(2, 10, device="cuda:0")
        output = model(x)

        # Verify output shape and decompression
        assert output.shape == (2, 10)
        assert model.linear.weight.dtype == torch.float32
        assert not hasattr(model.linear, "weight_packed")

    # Ensure all ranks complete
    dist.barrier()
