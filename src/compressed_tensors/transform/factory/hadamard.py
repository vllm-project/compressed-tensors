# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from compressed_tensors.transform import TransformArgs, TransformScheme
from compressed_tensors.transform.factory.base import TransformBase, TransformFactory
from compressed_tensors.transform.utils.hadamard import deterministic_hadamard_matrix
from compressed_tensors.transform.utils.matrix import (
    apply_transform_weight,
    get_transform_size,
)
from compressed_tensors.utils import get_execution_device, get_offloaded_device
from compressed_tensors.utils.helpers import ParameterizedDefaultDict
from torch import Tensor, device, dtype
from torch.nn import Module, Parameter


@TransformFactory.register("hadamard")
class HadamardFactory(TransformFactory):
    """
    Factory used to apply hadamard transforms to a model

    :param name: name associated with transform scheme
    :param scheme: transform scheme which defines how transforms should be created
    :param seed: random seed used to transform weight randomization
    """

    def __init__(self, name: str, scheme: TransformScheme, seed: int | None = None):
        super().__init__(name, scheme, seed)
        self.weights: dict[int, Parameter] = {}
        self.online_weights: dict[int, Parameter] = {}
        self.perms = ParameterizedDefaultDict(self._create_permutation)

    def create_transform(self, module: Module, args: TransformArgs):
        """
        Create a HadamardTransform for applying to a module. Transforms with the same
        size, dtype, and device are cached

        :param module: parent module that transform will be applied to
        :param args: defines how the transform will be applied to the module
        """
        size = get_transform_size(module, args.location, self.scheme.head_dim)
        exec_device = get_execution_device(module)
        device = get_offloaded_device(module)

        if self.scheme.requires_grad or self.scheme.precision == torch.float64:
            if size not in self.weights:
                self.weights[size] = self._create_weight(
                    size, device, exec_device, self.scheme.precision
                )
            weight = self.weights[size]
        elif args.is_online():
            if size not in self.online_weights:
                if size in self.weights:
                    # Cast cached offline float64 weight without re-sampling
                    self.online_weights[size] = Parameter(
                        self.weights[size].data.to(dtype=self.scheme.precision),
                        requires_grad=False,
                    )
                else:
                    # Construct directly in scheme.precision to avoid unused float64
                    # allocations for online-only schemes
                    self.online_weights[size] = self._create_weight(
                        size, device, exec_device, self.scheme.precision
                    )
            weight = self.online_weights[size]
        else:
            if size not in self.weights:
                if size in self.online_weights:
                    # Hadamard entries are exact {-1, +1}; cast to float64 directly
                    self.weights[size] = Parameter(
                        self.online_weights[size].data.to(dtype=torch.float64),
                        requires_grad=False,
                    )
                else:
                    self.weights[size] = self._create_weight(
                        size, device, exec_device, torch.float64
                    )
            weight = self.weights[size]

        # TODO: permutations should be keyed by fused modules, not size
        perm = self.perms[size] if self.scheme.randomize else None
        return HadamardTransform(weight, perm, self.scheme, args, type(module))

    def _create_weight(
        self,
        size: int,
        device: device,
        construct_device: device,
        precision: dtype,
    ) -> Parameter:
        data = deterministic_hadamard_matrix(size, precision, construct_device)
        data = data.to(device=device)
        return Parameter(data, requires_grad=self.scheme.requires_grad)

    def _create_permutation(self, size: int) -> Parameter:
        data = torch.randperm(size, generator=self.generator)
        return Parameter(data, requires_grad=False)


class HadamardTransform(TransformBase):
    _dynamic_tied_weights_keys: list[str] = ["weight", "perm"]

    def __init__(
        self,
        weight: Parameter,
        perm: Parameter | None,
        scheme: TransformScheme,
        args: TransformArgs,
        module_type: type[torch.nn.Module],
    ):
        super().__init__()
        self.weight = weight
        self.perm = perm
        self.scheme = scheme
        self.args = args
        self.module_type = module_type
        self._scale = torch.tensor(weight.size(0), dtype=torch.float64).sqrt()

    def forward(self, value: Tensor) -> Tensor:
        weight = self.weight

        if self.perm is not None:
            weight = weight[self.perm][:, self.perm]

        if self.args.inverse:
            weight = weight.T

        return (
            apply_transform_weight(
                weight.to(device=value.device),
                value.to(dtype=weight.dtype),
                self.args.location,
                self.module_type,
            )
            / self._scale
        ).to(value.dtype)
