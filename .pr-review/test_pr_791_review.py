"""Local regression checks for compressed-tensors PR #791.

Run from ~/repos/compressed-tensors:
PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 \
    ../llm-compressor/.venv/bin/python -m pytest .pr-review/test_pr_791_review.py -q

Uses tiny local tensors; the Hub download test mocks file resolution.
"""

import json
from pathlib import Path
from unittest.mock import patch

import torch
from compressed_tensors.utils import safetensors_load
from compressed_tensors.utils.mtp import save_mtp_tensors_to_checkpoint
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME


def make_source(root: Path, index_name: str | None = None) -> Path:
    source = root / "source"
    source.mkdir()
    shard_name = "mtp-shard.safetensors" if index_name else SAFE_WEIGHTS_NAME
    save_file({"mtp.layer0.weight": torch.ones(3, 3)}, str(source / shard_name))
    if index_name:
        (source / index_name).write_text(
            json.dumps({"weight_map": {"mtp.layer0.weight": shard_name}})
        )
    return source


def make_destination(root: Path, metadata: dict | None = None) -> Path:
    destination = root / "destination"
    destination.mkdir()
    shard_name = "backbone.safetensors" if metadata is not None else SAFE_WEIGHTS_NAME
    save_file({"model.layer0.weight": torch.ones(4, 4)}, str(destination / shard_name))
    if metadata is not None:
        (destination / SAFE_WEIGHTS_INDEX_NAME).write_text(
            json.dumps(
                {
                    "metadata": metadata,
                    "weight_map": {"model.layer0.weight": shard_name},
                }
            )
        )
    return destination


def test_single_file_destination_counts_bytes(tmp_path):
    source = make_source(tmp_path)
    destination = make_destination(tmp_path)
    save_mtp_tensors_to_checkpoint(str(source), str(destination))
    metadata = json.loads((destination / SAFE_WEIGHTS_INDEX_NAME).read_text())["metadata"]
    # 16 float32 backbone values + 9 float32 MTP values = 100 bytes.
    assert metadata["total_size"] == (16 + 9) * 4
    assert metadata["total_parameters"] == 16 + 9


def test_existing_map_without_totals_does_not_report_partial_totals(tmp_path):
    source = make_source(tmp_path)
    destination = make_destination(tmp_path, metadata={})
    save_mtp_tensors_to_checkpoint(str(source), str(destination))
    metadata = json.loads((destination / SAFE_WEIGHTS_INDEX_NAME).read_text())["metadata"]
    assert metadata == {"total_size": 100, "total_parameters": 25}


def test_single_file_destination_supports_boolean_buffers(tmp_path):
    source = make_source(tmp_path)
    destination = make_destination(tmp_path)
    save_file(
        {
            "model.layer0.weight": torch.ones(4, 4),
            "model.mask": torch.ones(2, 2, dtype=torch.bool),
        },
        str(destination / SAFE_WEIGHTS_NAME),
    )
    save_mtp_tensors_to_checkpoint(str(source), str(destination))
    index = json.loads((destination / SAFE_WEIGHTS_INDEX_NAME).read_text())
    assert "model.mask" in index["weight_map"]


def test_source_with_nonstandard_safetensors_index(tmp_path):
    source = make_source(tmp_path, "consolidated.safetensors.index.json")
    destination = make_destination(tmp_path, {"total_size": 64, "total_parameters": 16})
    save_mtp_tensors_to_checkpoint(str(source), str(destination))
    assert (destination / "model_mtp.safetensors").exists()


def test_hub_source_downloads_only_mtp_shards_and_opens_each_once(tmp_path):
    source = make_source(tmp_path, SAFE_WEIGHTS_INDEX_NAME)
    save_file(
        {
            "mtp.layer0.weight": torch.ones(3, 3),
            "mtp.layer1.weight": torch.ones(3, 3),
        },
        str(source / "mtp-shard.safetensors"),
    )
    (source / SAFE_WEIGHTS_INDEX_NAME).write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.layer0.weight": "large-backbone-shard.safetensors",
                    "mtp.layer0.weight": "mtp-shard.safetensors",
                    "mtp.layer1.weight": "mtp-shard.safetensors",
                }
            }
        )
    )
    destination = make_destination(tmp_path, {"total_size": 64, "total_parameters": 16})
    (destination / "config.json").write_text(
        json.dumps({"quantization_config": {"ignore": ["lm_head"]}})
    )
    requested_source_files = []

    def resolve(model, filename, **kwargs):
        if model == "review/mock-hub-model":
            requested_source_files.append(filename)
            path = source / filename
        else:
            path = Path(model) / filename
        assert path.exists(), f"Requested an unrelated/missing file: {filename}"
        return str(path)

    with (
        patch.object(safetensors_load, "cached_file", side_effect=resolve),
        patch.object(safetensors_load, "safe_open", wraps=safe_open) as opened,
    ):
        save_mtp_tensors_to_checkpoint("review/mock-hub-model", str(destination))

    assert requested_source_files == [SAFE_WEIGHTS_INDEX_NAME, "mtp-shard.safetensors"]
    assert opened.call_count == 1
    index = json.loads((destination / SAFE_WEIGHTS_INDEX_NAME).read_text())
    assert index["metadata"] == {"total_size": 136, "total_parameters": 34}
    config = json.loads((destination / "config.json").read_text())
    assert config["quantization_config"]["ignore"] == ["lm_head", "re:^mtp.*"]

    # Repeating the operation should not increase the metadata totals.
    with patch.object(safetensors_load, "cached_file", side_effect=resolve):
        save_mtp_tensors_to_checkpoint("review/mock-hub-model", str(destination))
    assert json.loads((destination / SAFE_WEIGHTS_INDEX_NAME).read_text()) == index
