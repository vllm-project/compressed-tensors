# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
from unittest.mock import patch

import pytest
import torch
from compressed_tensors.quantization import QuantizationConfig, QuantizationScheme
from compressed_tensors.utils.mtp import save_mtp_tensors_to_checkpoint
from compressed_tensors.utils.safetensors_load import get_weight_mappings
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_safetensors(path: str, tensors: dict) -> None:
    """Save a dict of tensors as a safetensors file."""
    save_file({k: v.contiguous() for k, v in tensors.items()}, path)


def _read_safetensors(path: str) -> dict:
    """Load all tensors from a safetensors file into a plain dict."""
    result = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            result[key] = f.get_tensor(key)
    return result


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def source_dir(tmp_path):
    """
    Multi-shard source checkpoint containing both regular model tensors and MTP
    tensors (prefixed with "mtp"), along with a model.safetensors.index.json
    that maps each key to its shard file.
    """
    src = tmp_path / "source"
    src.mkdir()

    shard1 = {
        "model.layer0.weight": torch.randn(4, 4),
        "mtp.layer0.weight": torch.randn(3, 3),
    }
    shard2 = {
        "model.layer1.weight": torch.randn(4, 4),
        "mtp.layer1.weight": torch.randn(3, 3),
    }

    _make_safetensors(str(src / "model-00001-of-00002.safetensors"), shard1)
    _make_safetensors(str(src / "model-00002-of-00002.safetensors"), shard2)

    index = {
        "metadata": {},
        "weight_map": {
            "model.layer0.weight": "model-00001-of-00002.safetensors",
            "mtp.layer0.weight": "model-00001-of-00002.safetensors",
            "model.layer1.weight": "model-00002-of-00002.safetensors",
            "mtp.layer1.weight": "model-00002-of-00002.safetensors",
        },
    }
    with open(src / SAFE_WEIGHTS_INDEX_NAME, "w") as f:
        json.dump(index, f)

    return src


@pytest.fixture()
def dest_dir_with_index(tmp_path):
    """
    Destination checkpoint directory pre-populated with a single model shard
    and a model.safetensors.index.json whose metadata carries the shard's
    totals. Represents the common quantized-model output where an index
    already exists and should be updated in place.
    """
    dest = tmp_path / "dest_index"
    dest.mkdir()

    tensors = {"model.layer0.weight": torch.randn(4, 4)}
    shard_name = "model-00001-of-00001.safetensors"
    _make_safetensors(str(dest / shard_name), tensors)

    index = {
        "metadata": {
            "total_parameters": sum(t.numel() for t in tensors.values()),
            "total_size": sum(t.nbytes for t in tensors.values()),
        },
        "weight_map": {"model.layer0.weight": shard_name},
    }
    with open(dest / SAFE_WEIGHTS_INDEX_NAME, "w") as f:
        json.dump(index, f)

    return dest


@pytest.fixture()
def dest_dir_index_missing_totals(tmp_path):
    """
    Destination checkpoint directory like dest_dir_with_index, but whose index
    metadata lacks the total_size/total_parameters entries. Totals should be
    computed from the existing tensors instead of being assumed to be zero.
    """
    dest = tmp_path / "dest_missing_totals"
    dest.mkdir()

    tensors = {"model.layer0.weight": torch.randn(4, 4)}
    shard_name = "model-00001-of-00001.safetensors"
    _make_safetensors(str(dest / shard_name), tensors)

    index = {
        "metadata": {},
        "weight_map": {"model.layer0.weight": shard_name},
    }
    with open(dest / SAFE_WEIGHTS_INDEX_NAME, "w") as f:
        json.dump(index, f)

    return dest


@pytest.fixture()
def source_dir_consolidated_index(tmp_path):
    """
    Multi-shard source checkpoint that uses a nonstandard index filename
    (consolidated.safetensors.index.json), as is the case for e.g.
    RedHatAI/Mistral-Small-4-119B-2603-NVFP4.
    """
    src = tmp_path / "source_consolidated"
    src.mkdir()

    shard1 = {
        "model.layer0.weight": torch.randn(4, 4),
        "mtp.layer0.weight": torch.randn(3, 3),
    }
    shard2 = {
        "model.layer1.weight": torch.randn(4, 4),
        "mtp.layer1.weight": torch.randn(3, 3),
    }

    _make_safetensors(str(src / "consolidated-00001-of-00002.safetensors"), shard1)
    _make_safetensors(str(src / "consolidated-00002-of-00002.safetensors"), shard2)

    index = {
        "metadata": {},
        "weight_map": {
            "model.layer0.weight": "consolidated-00001-of-00002.safetensors",
            "mtp.layer0.weight": "consolidated-00001-of-00002.safetensors",
            "model.layer1.weight": "consolidated-00002-of-00002.safetensors",
            "mtp.layer1.weight": "consolidated-00002-of-00002.safetensors",
        },
    }
    with open(src / "consolidated.safetensors.index.json", "w") as f:
        json.dump(index, f)

    return src


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSaveMtpTensorsToCheckpoint:
    """
    Tests for save_mtp_tensors_to_checkpoint, which extracts tensors whose
    keys start with a given prefix (default "mtp") from a source checkpoint and
    appends them as a new shard to a destination checkpoint directory, updating
    the destination's model.safetensors.index.json accordingly.
    """

    def test_mtp_tensors_saved_correctly(self, source_dir, dest_dir_with_index):
        """
        Verify that the MTP shard is created in the destination directory and
        that its tensor values are numerically identical to those in the source.
        Also checks that only MTP-prefixed keys are included in the shard (no
        regular model weights leak through).
        """
        # Collect expected MTP tensors directly from source shards
        expected = {}
        for shard in (
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ):
            with safe_open(str(source_dir / shard), framework="pt", device="cpu") as f:
                for key in f.keys():
                    if key.startswith("mtp"):
                        expected[key] = f.get_tensor(key)

        save_mtp_tensors_to_checkpoint(str(source_dir), str(dest_dir_with_index))

        mtp_shard_path = str(dest_dir_with_index / "model_mtp.safetensors")
        assert os.path.exists(mtp_shard_path)

        saved = _read_safetensors(mtp_shard_path)
        assert set(saved.keys()) == set(expected.keys())
        for key in expected:
            assert torch.equal(saved[key], expected[key])
        assert all(k.startswith("mtp") for k in saved)

    def test_mtp_tensors_saved_from_checkpoint_with_existing_mtp_shard(
        self, dest_dir_with_index, tmp_path
    ):
        """
        Verify that a checkpoint produced by save_mtp_tensors_to_checkpoint can
        itself be used as a source for copying MTP tensors into another checkpoint.
        """
        src = tmp_path / "src_with_mtp_shard"
        src.mkdir()

        model_tensors = {"model.layer0.weight": torch.randn(4, 4)}
        mtp_tensors = {"mtp.layer0.weight": torch.randn(3, 3)}
        _make_safetensors(str(src / SAFE_WEIGHTS_NAME), model_tensors)
        _make_safetensors(str(src / "model_mtp.safetensors"), mtp_tensors)

        index = {
            "metadata": {},
            "weight_map": {
                "model.layer0.weight": SAFE_WEIGHTS_NAME,
                "mtp.layer0.weight": "model_mtp.safetensors",
            },
        }
        with open(src / SAFE_WEIGHTS_INDEX_NAME, "w") as f:
            json.dump(index, f)

        save_mtp_tensors_to_checkpoint(str(src), str(dest_dir_with_index))

        saved = _read_safetensors(str(dest_dir_with_index / "model_mtp.safetensors"))
        assert set(saved.keys()) == {"mtp.layer0.weight"}
        assert torch.equal(saved["mtp.layer0.weight"], mtp_tensors["mtp.layer0.weight"])

    def test_index_updated(self, source_dir, dest_dir_with_index):
        """
        Verify that after the call the destination index file contains MTP keys
        pointing to the new shard, existing keys are preserved, and
        metadata totals are incremented by the added MTP tensors.
        """
        # Capture the destination index totals prior to the update
        with open(dest_dir_with_index / SAFE_WEIGHTS_INDEX_NAME) as f:
            initial_metadata = json.load(f).get("metadata", {})
        initial_size = initial_metadata.get("total_size", 0)
        initial_parameters = initial_metadata.get("total_parameters", 0)
        # the baseline totals must be non-zero, otherwise this test would not
        # distinguish an incremental update from a from-scratch overwrite
        assert initial_size > 0
        assert initial_parameters > 0

        save_mtp_tensors_to_checkpoint(str(source_dir), str(dest_dir_with_index))

        with open(dest_dir_with_index / SAFE_WEIGHTS_INDEX_NAME) as f:
            index = json.load(f)

        weight_map = index["weight_map"]

        # MTP keys added, pointing to the new shard
        assert weight_map.get("mtp.layer0.weight") == "model_mtp.safetensors"
        assert weight_map.get("mtp.layer1.weight") == "model_mtp.safetensors"

        # Pre-existing keys must not be removed
        assert "model.layer0.weight" in weight_map

        # metadata totals are incremented by the size/parameters of the MTP tensors
        mtp_tensors = _read_safetensors(
            str(dest_dir_with_index / "model_mtp.safetensors")
        )
        expected_size = initial_size + sum(t.nbytes for t in mtp_tensors.values())
        expected_parameters = initial_parameters + sum(
            t.numel() for t in mtp_tensors.values()
        )
        assert index["metadata"]["total_size"] == expected_size
        assert index["metadata"]["total_parameters"] == expected_parameters

    def test_index_missing_totals_computed(
        self, source_dir, dest_dir_index_missing_totals
    ):
        """
        Verify that when the destination index exists but is missing the
        metadata totals, they are computed from the tensors already referenced
        by the index rather than being assumed to be zero, and then
        incremented by the added MTP tensors.
        """
        save_mtp_tensors_to_checkpoint(
            str(source_dir), str(dest_dir_index_missing_totals)
        )

        with open(dest_dir_index_missing_totals / SAFE_WEIGHTS_INDEX_NAME) as f:
            index = json.load(f)

        # totals are bytes/parameter counts of the existing destination
        # tensors plus the newly added MTP tensors, not zero plus the MTP
        # tensors
        existing = _read_safetensors(
            str(dest_dir_index_missing_totals / "model-00001-of-00001.safetensors")
        )
        added = _read_safetensors(
            str(dest_dir_index_missing_totals / "model_mtp.safetensors")
        )
        expected_size = sum(t.nbytes for t in existing.values()) + sum(
            t.nbytes for t in added.values()
        )
        expected_parameters = sum(t.numel() for t in existing.values()) + sum(
            t.numel() for t in added.values()
        )
        assert index["metadata"]["total_size"] == expected_size
        assert index["metadata"]["total_parameters"] == expected_parameters

    def test_nonstandard_source_index_name(
        self, source_dir_consolidated_index, dest_dir_with_index
    ):
        """
        Verify that MTP tensors are extracted from a source model whose index
        file uses a nonstandard name (consolidated.safetensors.index.json)
        instead of model.safetensors.index.json.
        """
        save_mtp_tensors_to_checkpoint(
            str(source_dir_consolidated_index), str(dest_dir_with_index)
        )

        saved = _read_safetensors(str(dest_dir_with_index / "model_mtp.safetensors"))
        assert set(saved.keys()) == {"mtp.layer0.weight", "mtp.layer1.weight"}

        # saved values are identical to the ones in the source shards
        expected = {}
        for shard in (
            "consolidated-00001-of-00002.safetensors",
            "consolidated-00002-of-00002.safetensors",
        ):
            with safe_open(
                str(source_dir_consolidated_index / shard), framework="pt", device="cpu"
            ) as f:
                for key in f.keys():
                    if key.startswith("mtp"):
                        expected[key] = f.get_tensor(key)
        for key in expected:
            assert torch.equal(saved[key], expected[key])

    def test_nonstandard_dest_index_name(self, source_dir, tmp_path):
        """
        Verify that when the destination index file uses a nonstandard name,
        it is updated in place rather than producing a second, standard-named
        index alongside the stale one.
        """
        dest = tmp_path / "dest_consolidated"
        dest.mkdir()

        tensors = {"model.layer0.weight": torch.randn(4, 4)}
        _make_safetensors(str(dest / "consolidated.safetensors"), tensors)

        index = {
            "metadata": {
                "total_parameters": sum(t.numel() for t in tensors.values()),
                "total_size": sum(t.nbytes for t in tensors.values()),
            },
            "weight_map": {"model.layer0.weight": "consolidated.safetensors"},
        }
        with open(dest / "consolidated.safetensors.index.json", "w") as f:
            json.dump(index, f)

        save_mtp_tensors_to_checkpoint(str(source_dir), str(dest))

        # the nonstandard index is updated in place and no second index file
        # is created
        assert not (dest / SAFE_WEIGHTS_INDEX_NAME).exists()
        with open(dest / "consolidated.safetensors.index.json") as f:
            updated = json.load(f)

        assert updated["weight_map"].get("mtp.layer0.weight") == "model_mtp.safetensors"
        assert updated["weight_map"].get("mtp.layer1.weight") == "model_mtp.safetensors"
        assert "model.layer0.weight" in updated["weight_map"]

    def test_single_shard_dest_creates_index(self, source_dir, tmp_path):
        """
        Verify that when the destination has no index file (only a
        model.safetensors), the function synthesises one that includes both the
        original model keys and the newly added MTP keys.
        """
        dest = tmp_path / "dest_single"
        dest.mkdir()
        _make_safetensors(
            str(dest / SAFE_WEIGHTS_NAME), {"model.layer0.weight": torch.randn(4, 4)}
        )

        save_mtp_tensors_to_checkpoint(str(source_dir), str(dest))

        index_path = dest / SAFE_WEIGHTS_INDEX_NAME
        assert index_path.exists()

        with open(index_path) as f:
            index = json.load(f)

        assert (
            index["weight_map"].get("model.layer0.weight")
            == "model_backbone.safetensors"
        )
        assert index["weight_map"].get("mtp.layer0.weight") == "model_mtp.safetensors"
        assert not (dest / SAFE_WEIGHTS_NAME).exists()
        assert set(get_weight_mappings(str(dest))) == set(index["weight_map"])

        # metadata totals cover both the backbone and the MTP tensors and are
        # measured in bytes
        backbone = _read_safetensors(str(dest / "model_backbone.safetensors"))
        mtp = _read_safetensors(str(dest / "model_mtp.safetensors"))
        assert index["metadata"]["total_size"] == sum(
            t.nbytes for t in backbone.values()
        ) + sum(t.nbytes for t in mtp.values())
        assert index["metadata"]["total_parameters"] == sum(
            t.numel() for t in backbone.values()
        ) + sum(t.numel() for t in mtp.values())

    def test_selected_copy_preserves_weights_and_expanded_ignores(
        self, tmp_path, dest_dir_with_index
    ):
        source = tmp_path / "selected.safetensors"
        weights = {
            f"model.mtp.layers.0.experts.{i}.up_proj.weight": torch.randn(4, 4)
            for i in range(32)
        }
        weights["model.layers.2.eh_proj.weight"] = torch.randn(4, 4)
        selected = dict.fromkeys(weights, str(source))
        weights["model.layers.0.weight"] = torch.randn(4, 4)
        _make_safetensors(str(source), weights)
        config_path = dest_dir_with_index / "config.json"
        user_regex = "re:.*preserve.*"
        targets = ["Linear", r"re:^model\.layers\."]
        initial = QuantizationConfig(
            config_groups={"group_0": QuantizationScheme(targets=targets)},
            ignore=["lm_head", user_regex],
        )
        config_path.write_text(
            json.dumps({"quantization_config": initial.model_dump()})
        )
        index_path = dest_dir_with_index / SAFE_WEIGHTS_INDEX_NAME
        snapshots = []
        with patch(
            "compressed_tensors.utils.mtp._fetch_and_save_prefix_tensors"
        ) as fetch:
            for _ in range(2):
                save_mtp_tensors_to_checkpoint(
                    "unused/source",
                    str(dest_dir_with_index),
                    source_weight_map=selected,
                )
                snapshots.append((config_path.read_bytes(), index_path.read_bytes()))
            fetch.assert_not_called()
        assert snapshots[0] == snapshots[1]
        saved = _read_safetensors(str(dest_dir_with_index / "model_mtp.safetensors"))
        assert set(saved) == set(selected)
        assert all(torch.equal(tensor, weights[name]) for name, tensor in saved.items())
        assert set(get_weight_mappings(str(dest_dir_with_index))) == {
            "model.layer0.weight",
            *selected,
        }
        config = json.loads(config_path.read_text())["quantization_config"]
        names = [name.removesuffix(".weight") for name in selected]
        assert config["ignore"] == ["lm_head", user_regex, *names]
        assert config["config_groups"] == initial.model_dump()["config_groups"]
        restored = QuantizationConfig.model_validate(config)
        assert restored.ignore == ["lm_head", user_regex, *names]
        assert restored.model_dump()["ignore"] == config["ignore"]
        # Exact ignores can be removed by a later pass; user regexes stay.
        scheme = QuantizationScheme(targets=[names[0], user_regex], format="dense")
        with pytest.warns(UserWarning):
            restored.merge(QuantizationConfig(config_groups={"mtp": scheme}))
        expected = {"lm_head", user_regex, *names[1:]}
        assert set(restored.ignore) == expected
        reloaded = QuantizationConfig.model_validate_json(restored.model_dump_json())
        assert set(reloaded.ignore) == expected

    def test_empty_selection_warns_without_prefix_lookup(self, tmp_path):
        with (
            patch("compressed_tensors.utils.mtp.logger.warning") as warning,
            patch(
                "compressed_tensors.utils.mtp._fetch_and_save_prefix_tensors"
            ) as fetch,
        ):
            save_mtp_tensors_to_checkpoint(
                "unused/source", str(tmp_path), source_weight_map={}
            )
        fetch.assert_not_called()
        warning.assert_called_once_with("No MTP weights were explicitly selected")
        assert not list(tmp_path.iterdir())

    def test_no_mtp_tensors_no_op(self, dest_dir_with_index, tmp_path):
        """
        Verify that when the source checkpoint has no tensors matching the MTP
        prefix, the function logs a warning and returns without writing any shard.
        """
        src = tmp_path / "src_no_mtp"
        src.mkdir()
        _make_safetensors(
            str(src / SAFE_WEIGHTS_NAME), {"model.weight": torch.randn(4, 4)}
        )

        save_mtp_tensors_to_checkpoint(str(src), str(dest_dir_with_index))
        assert not os.path.exists(str(dest_dir_with_index / "model_mtp.safetensors"))

    def test_empty_dest_creates_index(self, source_dir, tmp_path):
        """
        Verify that when the destination directory contains neither
        model.safetensors.index.json nor model.safetensors, a fresh index is
        synthesised containing only the newly added MTP keys.
        """
        empty_dest = tmp_path / "dest_empty"
        empty_dest.mkdir()

        save_mtp_tensors_to_checkpoint(str(source_dir), str(empty_dest))

        index_path = empty_dest / SAFE_WEIGHTS_INDEX_NAME
        assert index_path.exists()

        with open(index_path) as f:
            index = json.load(f)

        assert index["weight_map"].get("mtp.layer0.weight") == "model_mtp.safetensors"
        assert index["weight_map"].get("mtp.layer1.weight") == "model_mtp.safetensors"

        # the fresh index's totals reflect exactly the newly added MTP
        # tensors, measured in bytes
        added = _read_safetensors(str(empty_dest / "model_mtp.safetensors"))
        assert index["metadata"]["total_size"] == sum(t.nbytes for t in added.values())
        assert index["metadata"]["total_parameters"] == sum(
            t.numel() for t in added.values()
        )

    def test_custom_mtp_prefix(self, dest_dir_with_index, tmp_path):
        """
        Verify that when a non-default mtp_prefix is supplied, only tensors
        whose keys start with that prefix are extracted. Tensors matching the
        default "mtp" prefix but not the custom one must be excluded.
        """
        src = tmp_path / "src_custom"
        src.mkdir()
        _make_safetensors(
            str(src / SAFE_WEIGHTS_NAME),
            {
                "model.weight": torch.randn(4, 4),
                "speculative.layer0.weight": torch.randn(3, 3),
                "mtp.layer0.weight": torch.randn(3, 3),  # should be ignored
            },
        )

        save_mtp_tensors_to_checkpoint(
            str(src), str(dest_dir_with_index), mtp_prefix="speculative"
        )

        saved = _read_safetensors(str(dest_dir_with_index / "model_mtp.safetensors"))
        assert set(saved.keys()) == {"speculative.layer0.weight"}
