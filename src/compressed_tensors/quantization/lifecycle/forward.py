# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import wraps
from typing import Callable

import torch
from compressed_tensors.quantization.lifecycle.codebook import codebook_fake_quantize
from compressed_tensors.quantization.lifecycle.forward_helpers import (
    _apply_quantize_op,
    _process_block,
    _process_group,
)
from compressed_tensors.quantization.quant_args import (
    DynamicType,
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from compressed_tensors.quantization.quant_config import QuantizationStatus
from compressed_tensors.quantization.quant_scheme import QuantizationScheme
from compressed_tensors.quantization.utils import (
    calculate_range,
    compute_dynamic_scales_and_zp,
)
from compressed_tensors.utils import patch_attr
from torch.nn import Module


__all__ = [
    "quantize",
    "dequantize",
    "fake_quantize",
    "set_forward_quantized",
    "set_forward_compressed",
    "remove_forward_compressed",
    "forward_quantize",
]


@torch.no_grad()
def quantize(
    x: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    args: QuantizationArgs,
    dtype: torch.dtype | None = None,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Quantize ``x`` using affine quantization parameters and the strategy in ``args``.
    Supported strategies include tensor, channel, token, group, tensor-group, block,
    and attention-head quantization. Group-based quantization requires the final input
    dimension to be divisible by ``group_size``. Codebook formats use
    :func:`codebook_quantize` instead.

    :param x: Input tensor
    :param scale: scale tensor
    :param zero_point: zero point tensor
    :param args: quantization args dictating how to quantize x
    :param dtype: optional dtype to cast the quantized output to
    :param global_scale: optional constant to scale the quantization scale during QDQ
    :return: quantized tensor
    """

    if args.type == QuantizationType.CODEBOOK:
        raise ValueError(
            "Codebook quantization produces indices and a codebook; "
            "use codebook_quantize instead"
        )

    return _process_quantization(
        x=x,
        scale=scale,
        zero_point=zero_point,
        args=args,
        dtype=dtype,
        do_quantize=True,
        do_dequantize=False,
        global_scale=global_scale,
    )


@torch.no_grad()
def dequantize(
    x_q: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor | None = None,
    args: QuantizationArgs | None = None,
    dtype: torch.dtype | None = None,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Dequantize a quantized input tensor ``x_q`` using the strategy specified in
    ``args``. The quantization arguments must be provided explicitly.

    :param x_q: quantized input tensor
    :param scale: scale tensor
    :param zero_point: zero point tensor
    :param args: quantization args used to quantize x_q
    :param dtype: optional dtype to cast the dequantized output to
    :param global_scale: optional constant to scale the quantization scale during QDQ
    :return: dequantized float tensor
    """
    if args is None:
        raise ValueError("Infering qargs from shape is no longer supported")

    if args.type == QuantizationType.CODEBOOK:
        raise ValueError(
            "Generic dequantize supports affine quantization only; "
            "use codebook_dequantize for codebook formats"
        )

    if dtype is None:
        dtype = scale.dtype

    return _process_quantization(
        x=x_q,
        scale=scale,
        zero_point=zero_point,
        args=args,
        do_quantize=False,
        do_dequantize=True,
        dtype=dtype,
        global_scale=global_scale,
    )


@torch.no_grad()
def fake_quantize(
    x: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    args: QuantizationArgs,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Fake-quantize ``x`` by applying affine quantization and then dequantization with
    the strategy specified in ``args``. Supported strategies include tensor, channel,
    token, group, tensor-group, block, and attention-head quantization. Group-based
    quantization requires the final input dimension to be divisible by ``group_size``.
    Codebook formats use :func:`codebook_fake_quantize` instead.

    :param x: Input tensor
    :param scale: scale tensor
    :param zero_point: zero point tensor
    :param args: quantization args dictating how to quantize x
    :param global_scale: optional constant to scale the quantization scale during QDQ
    :return: fake quantized tensor
    """
    if args.type == QuantizationType.CODEBOOK:
        raise ValueError(
            "Generic fake_quantize supports affine quantization only; "
            "use codebook_fake_quantize for codebook formats"
        )

    return _process_quantization(
        x=x,
        scale=scale,
        zero_point=zero_point,
        args=args,
        do_quantize=True,
        do_dequantize=True,
        global_scale=global_scale,
    )


@torch.no_grad()
def _process_quantization(
    x: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    args: QuantizationArgs,
    dtype: torch.dtype | None = None,
    do_quantize: bool = True,
    do_dequantize: bool = True,
    global_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    q_min, q_max = calculate_range(args, x.device)
    # Quantization parameters can remain on CPU when a module is offloaded while
    # its input is on an accelerator. Use local copies on the input device.
    scale = scale.to(device=x.device)
    if zero_point is not None:
        zero_point = zero_point.to(device=x.device)
    if global_scale is not None:
        global_scale = global_scale.to(device=x.device)

    if args.strategy == QuantizationStrategy.BLOCK:
        return _process_block(
            x,
            scale,
            zero_point,
            args,
            q_min,
            q_max,
            dtype,
            do_quantize,
            do_dequantize,
            global_scale,
        )
    elif args.strategy in (
        QuantizationStrategy.GROUP,
        QuantizationStrategy.TENSOR_GROUP,
    ):
        return _process_group(
            x,
            scale,
            zero_point,
            args,
            q_min,
            q_max,
            dtype,
            do_quantize,
            do_dequantize,
            global_scale,
        )
    else:
        # covers tensor, channel, token, and attn_head strategies
        return _apply_quantize_op(
            x,
            scale,
            zero_point,
            q_min,
            q_max,
            args,
            dtype,
            do_quantize,
            do_dequantize,
            global_scale,
        )


def set_forward_quantized(module: torch.nn.Linear | torch.nn.Embedding):
    """
    Replace a linear or embedding module's forward function with one that performs
    on-the-fly QDQ. Note that weight quantiation will be skipped for compressed modules.

    All QDQ operations can be skipped by setting `module.quantization_enabled = False`

    :param module: linear or embedding module whose forward function will be replaced
    """

    @wraps(module.forward.__func__)
    def quantized_forward(
        self: torch.nn.Linear | torch.nn.Embedding, input: torch.Tensor
    ) -> torch.Tensor:
        """
        Quantized forward pass of a linear or embedding module

        :param self: instance of linear or embedding module
        :param input: input activations to this module
        :return: linear or embedding output
        """
        scheme: QuantizationScheme | None = getattr(self, "quantization_scheme", None)
        status: QuantizationStatus | None = getattr(self, "quantization_status", None)
        enabled: bool = (
            getattr(self, "quantization_enabled", True)
            and scheme is not None
            and status is not None
        )
        weight = self.weight  # onload once
        weight_data = weight.data

        if enabled and scheme.input_activations:
            input = forward_quantize(self, input, "input", scheme.input_activations)

        if enabled and scheme.weights and status < QuantizationStatus.COMPRESSED:
            weight_data = forward_quantize(self, weight_data, "weight", scheme.weights)

        with patch_attr(weight, "data", weight_data):
            output = self.__class__.forward(self, input)

        if enabled and scheme.output_activations:
            output = forward_quantize(self, output, "output", scheme.output_activations)

        return output

    module.forward = quantized_forward.__get__(module)


def set_forward_compressed(
    module: torch.nn.Module,
    forward: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor],
):
    """
    Replace a module's forward function with one that runs directly on the module's
    compressed parameters. The replaced forward can be restored with
    `remove_forward_compressed`.

    :param module: compressed module whose forward function will be replaced
    :param forward: unbound forward function which takes the module and its input
    """
    decompressed_forward = module.forward.__func__

    @wraps(decompressed_forward)
    def compressed_forward(self: torch.nn.Module, input: torch.Tensor) -> torch.Tensor:
        return forward(self, input)

    compressed_forward._is_compressed_forward = True
    module.forward = compressed_forward.__get__(module)


def remove_forward_compressed(module: torch.nn.Module):
    """
    Restore the forward function which was replaced by `set_forward_compressed`.
    Does nothing if the module does not have a compressed forward.

    :param module: module whose compressed forward function will be removed
    """
    if getattr(module.forward, "_is_compressed_forward", False):
        module.forward = module.forward.__wrapped__.__get__(module)


def forward_quantize(
    module: Module, value: torch.Tensor, base_name: str, args: "QuantizationArgs"
) -> torch.Tensor:
    # in compressed mode, the weight is already compressed and quantized so we don't
    # need to run fake quantization
    # TODO: remove this line, as this is already guarded by `set_forward_quantized`
    if (
        module.quantization_status >= QuantizationStatus.COMPRESSED
        and base_name == "weight"
    ):
        return value

    if value.numel() == 0:
        # if the tensor is empty,
        # skip quantization
        return value

    if args.type == QuantizationType.CODEBOOK:
        if base_name != "weight":
            raise ValueError("Codebook quantization is only supported for weights")
        codebooks = getattr(module, "weight_codebook", None)
        scales = getattr(module, "weight_scale", None)
        if codebooks is None or scales is None:
            raise ValueError(
                "Codebook qparams are not initialized; fit them in a codebook "
                "observer and attach weight_codebook and weight_scale before "
                "fake quantization"
            )
        return codebook_fake_quantize(
            value,
            codebooks,
            scales,
            args,
        )
    global_scale = getattr(module, f"{base_name}_global_scale", None)

    if args.dynamic in (True, DynamicType.LOCAL):
        # dynamic quantization - determine the scale/zp on the fly
        scale, zero_point = compute_dynamic_scales_and_zp(
            value=value, args=args, module=module, global_scale=global_scale
        )
    else:
        # static quantization - get scale and zero point from layer
        scale = getattr(module, f"{base_name}_scale")
        zero_point = getattr(module, f"{base_name}_zero_point", None)

    return fake_quantize(
        x=value,
        scale=scale,
        zero_point=zero_point,
        args=args,
        global_scale=global_scale,
    )
