# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
from collections import defaultdict

from compressed_tensors.base import QUANTIZATION_CONFIG_NAME
from compressed_tensors.utils.safetensors_load import (
    _fetch_and_save_prefix_tensors,
    find_config_path,
    find_safetensors_index,
    load_safetensor_index_data,
)
from loguru import logger
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME


__all__ = ["save_mtp_tensors_to_checkpoint"]


def save_mtp_tensors_to_checkpoint(
    source_model: str,
    dest_dir: str,
    mtp_prefix: str = "mtp",
    shard_name: str = "model_mtp.safetensors",
    *,
    source_weight_map: dict[str, str] | None = None,
):
    """
    Extracts MTP (Multi-Token Prediction) tensors from a source model checkpoint
    and saves them into a destination checkpoint directory. Updates the
    safetensors index to include the new MTP shard and updates the
    quantization_config ignore list in config.json so inference engines skip
    quantization for MTP layers.

    MTP layers are not quantized and are excluded from the model's state dict
    during quantization (e.g. via _keys_to_ignore_on_load_unexpected). This
    function copies them as-is from the original checkpoint so they are present
    in the final saved checkpoint.

    :param source_model: local path or HuggingFace stub of the original
        (unquantized) model to extract MTP tensors from
    :param dest_dir: path to the quantized checkpoint directory to save MTP
        tensors into
    :param mtp_prefix: key prefix used to identify MTP tensors, defaults to
        "mtp"
    :param shard_name: filename for the new shard written into dest_dir,
        defaults to "model_mtp.safetensors"
    :param source_weight_map: optional mapping of selected MTP tensor names to
        local shard paths. Bypasses source lookup and prefix filtering when provided.
    """
    # Extract MTP tensors from the original checkpoint and save them as a new
    # shard in dest_dir. MTP layers are not part of the quantized model so they
    # must be carried over as-is.
    if source_weight_map is None:
        mtp_tensors = _fetch_and_save_prefix_tensors(
            source_model, mtp_prefix, dest_dir, shard_name
        )
    else:
        by_shard = defaultdict(list)
        for name, path in source_weight_map.items():
            by_shard[path].append(name)
        mtp_tensors = {}
        for path, names in by_shard.items():
            with safe_open(path, framework="pt", device="cpu") as handle:
                mtp_tensors.update({name: handle.get_tensor(name) for name in names})
        if mtp_tensors:
            save_file(mtp_tensors, os.path.join(dest_dir, shard_name))
    if len(mtp_tensors) <= 0:
        if source_weight_map is None:
            logger.warning(f"Could not find MTP weights with prefix {mtp_prefix}")
        else:
            logger.warning("No MTP weights were explicitly selected")
        return

    # update/ create safetensors index
    safetensor_index = load_safetensor_index_data(dest_dir)
    weight_map = safetensor_index["weight_map"]

    # Loaders prefer model.safetensors over an index when both exist.
    backbone = os.path.join(dest_dir, "model.safetensors")
    if os.path.exists(backbone):
        os.replace(backbone, os.path.join(dest_dir, "model_backbone.safetensors"))
        weight_map = safetensor_index["weight_map"] = {
            name: (
                "model_backbone.safetensors" if shard == "model.safetensors" else shard
            )
            for name, shard in weight_map.items()
        }

    # only update metadata for tensors that are newly added to the weight map
    # so that repeated calls do not double count
    new_tensors = [key for key in mtp_tensors if key not in weight_map]
    weight_map.update({key: shard_name for key in mtp_tensors})

    # totals are guaranteed to exist (values missing from the index are
    # computed from the destination's own tensors) and total_size is measured
    # in bytes, matching the byte size written by load_safetensor_index_data
    metadata = safetensor_index["metadata"]
    metadata["total_parameters"] += sum(mtp_tensors[key].numel() for key in new_tensors)
    metadata["total_size"] += sum(mtp_tensors[key].nbytes for key in new_tensors)

    # write the index back to the file it was loaded from, so that
    # non-standard index names aren't left stale next to a new one
    index_path = find_safetensors_index(dest_dir)
    if index_path is None:
        index_path = os.path.join(dest_dir, SAFE_WEIGHTS_INDEX_NAME)
    with open(index_path, "w") as file:
        json.dump(safetensor_index, file, indent=2, sort_keys=True)

    # Update quantization_config.ignore in config.json so inference engines
    # know not to apply quantization to MTP layers
    config_path = find_config_path(dest_dir)
    if config_path is not None:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        quant_config = config.get(QUANTIZATION_CONFIG_NAME)
        if quant_config is not None:
            ignore_list = quant_config.get("ignore") or []
            ignores = (
                [
                    name.removesuffix(".weight")
                    for name in mtp_tensors
                    if name.endswith(".weight")
                ]
                if source_weight_map is not None
                else [f"re:^{mtp_prefix}.*"]
            )
            updated_ignores = list(dict.fromkeys([*ignore_list, *ignores]))
            if updated_ignores != ignore_list:
                quant_config["ignore"] = updated_ignores
                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(config, f, indent=2)

    logger.info(f"Copied MTP weights from {source_model} to {dest_dir}")
