# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Iterable

import torch
from compressed_tensors.config import CompressionFormat
from compressed_tensors.entrypoints.convert.converters import Converter
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationConfig,
    QuantizationScheme,
    QuantizationStatus,
)
from compressed_tensors.quantization.quant_scheme import NVFP4
from compressed_tensors.utils.match import match_name, match_quantizable_tensors


class ModelOptNvfp4Converter(Converter):
    """
    Convert params from modelopt NVFP4 to CT NVFP4 convention,
    and optionally the kv_cache_scheme
    """

    def __init__(
        self,
        ignore: Iterable[str] = tuple(),
        targets: Iterable[str] = tuple(),
        kv_cache_scheme: QuantizationArgs | None = None,
    ):
        self.ignore = ignore
        self.targets = targets
        self.kv_cache_scheme = kv_cache_scheme

        self.param_names = ["input_scale", "weight", "weight_scale", "weight_scale_2"]
        if self.kv_cache_scheme is not None:
            self.param_names += ["k_scale", "v_scale"]

    def validate(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Process, then flag non-ignored qparams without a converted weight and
        targeted packed weights with an invalid dtype or missing weight scales.
        Returns the processed tensors so chained converters observe the
        resulting format.
        """
        tensors = self.process(tensors)

        source_qparams = {"input_scale", "weight_scale", "weight_scale_2"}
        orphans = []
        for name in tensors:
            module_name, _, param_name = name.rpartition(".")
            if any(match_name(module_name, ign) for ign in self.ignore):
                continue
            converted = f"{module_name}.weight_packed" in tensors
            if param_name in source_qparams and not converted:
                orphans.append(name)
            elif param_name in {"k_scale", "v_scale"} and (
                self.kv_cache_scheme is None or not converted
            ):
                orphans.append(name)
        if orphans:
            raise ValueError(
                f"Found {len(orphans)} quantization param(s) without a converted "
                f"weight_packed, indicating untargeted or orphan qparams: {orphans}"
            )

        for module_name, name in match_quantizable_tensors(
            tensors, self.ignore, self.targets, param_targets=("weight_packed",)
        ):
            if tensors[name].dtype != torch.uint8:
                raise ValueError(
                    f"Expected {name} to have dtype torch.uint8, "
                    f"got {tensors[name].dtype}"
                )
            for param_name in ("weight_scale", "weight_global_scale"):
                scale_name = f"{module_name}.{param_name}"
                if scale_name not in tensors:
                    raise ValueError(f"Found {name} without corresponding {scale_name}")

        return tensors

    def process(self, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Map the modelopt NVFP4 tensors to the appropriate compressed-tensors
        NVFP4 format.
        Some tensors require rename, some require inversion
        - 1 / input_scale -> input_global_scale
        - uint8 weight -> weight_packed (unquantized weights are left unchanged)
        - 1 / weight_scale_2 -> weight_global_scale
        """
        for module_name, name in match_quantizable_tensors(
            tensors, self.ignore, self.targets, param_targets=self.param_names
        ):
            param_name = name.rpartition(".")[-1]

            match param_name:
                # input_scale -> input_global_scale F32
                case "input_scale":
                    # convert modelopt input_scale x -> 1/x
                    # https://github.com/vllm-project/vllm/blob/v0.13.0/vllm/model_executor/layers/quantization/modelopt.py#L1070-L1073
                    # https://github.com/vllm-project/vllm/blob/v0.13.0/vllm/model_executor/layers/quantization/modelopt.py#L1134
                    # https://github.com/vllm-project/vllm/blob/v0.13.0/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py#L190
                    tensors[f"{module_name}.input_global_scale"] = 1 / tensors[name]
                    del tensors[name]
                # weight -> weight_packed U8
                case "weight":
                    # ModelOpt packs two FP4 values per uint8; other weights
                    # (e.g. embeddings and lm_head) remain in their original dtype.
                    if tensors[name].dtype != torch.uint8:
                        continue
                    tensors[f"{module_name}.weight_packed"] = tensors[name]
                    del tensors[name]
                # weight_scale -> weight_scale F8_E4M3
                case "weight_scale":
                    pass
                # weight_scale_2 -> weight_global_scale F32
                case "weight_scale_2":
                    # convert modelopt weight_scale_2 x -> 1/x
                    # https://github.com/vllm-project/vllm/blob/v0.13.0/vllm/model_executor/layers/quantization/modelopt.py#L1066-L1068
                    # https://github.com/vllm-project/vllm/blob/v0.13.0/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py#L163-L166
                    tensors[f"{module_name}.weight_global_scale"] = 1 / tensors[name]
                    del tensors[name]
                case "k_scale" | "v_scale":
                    # convert kv cache scales to appropriate dtype
                    # often F32 in modelopt, defaults BF16 in compressed-tensors
                    tensors[name] = tensors[name].to(
                        self.kv_cache_scheme.scale_dtype or torch.bfloat16
                    )

        return tensors

    def get_dependencies(self, weight_name: str) -> set[str]:
        """
        Keep each quantized module's weight in the same job as its
        ``weight_scale`` (and its ``k_scale``/``v_scale``, if any), so that
        ``validate`` can match them even when the checkpoint stores them in
        different shards.

        Only modules that are NVFP4-quantized in the checkpoint carry a
        ``weight_scale``, so the scale is the primary tensor and the weight is
        its dependency. Keying on the weight instead would add dependencies to
        unquantized weights (embeddings, lm_head, routers) whenever targets
        are empty or ``"Linear"``, and those dependencies do not exist.

        Targeting uses the same rules as ``process``: empty targets or
        ``"Linear"`` select every module that is not ignored.
        """
        module_name, _, param_name = weight_name.rpartition(".")
        if param_name == "weight_scale":
            dependency = f"{module_name}.weight"
        elif param_name in ("k_scale", "v_scale") and self.kv_cache_scheme:
            dependency = f"{module_name}.weight_scale"
        else:
            return set()

        if not self._is_targeted(module_name):
            return set()

        return {dependency}

    def _is_targeted(self, module_name: str) -> bool:
        return any(
            True
            for _ in match_quantizable_tensors(
                {f"{module_name}.weight": None},
                self.ignore,
                self.targets,
                param_targets=("weight",),
            )
        )

    def _build_quant_config(self) -> QuantizationConfig:
        return QuantizationConfig(
            config_groups={
                "config_group_0": QuantizationScheme(
                    **NVFP4,
                    targets=self.targets,
                    format=CompressionFormat.nvfp4_pack_quantized.value,
                )
            },
            ignore=self.ignore,
            kv_cache_scheme=self.kv_cache_scheme,
            format=CompressionFormat.nvfp4_pack_quantized.value,
            quantization_status=QuantizationStatus.COMPRESSED.value,
        )

    def update_config(
        self, config: QuantizationConfig | None
    ) -> QuantizationConfig | None:
        quant_config = self._build_quant_config()
        if config is not None:
            config.merge(quant_config)
            return config
        return quant_config
