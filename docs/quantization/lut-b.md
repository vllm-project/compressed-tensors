---
title: LUT-B codebook quantization
---

# LUT-B codebook quantization

LUT-B represents each weight with a 3-bit index into an eight-entry E4M3 codebook,
plus an E8M0 scale. The codebook contains normalized values shared by one weight
tile. The scale granularity is part of the weight quantization scheme.

## Presets and scale layout

Both presets use `block_structure=[8, 64]`: each codebook covers an 8×64 weight
tile, and its 512 three-bit indices are packed into 192 bytes.

| Preset | `sub_block_structure` | Scales per 8×64 tile |
| --- | --- | ---: |
| `LUTB` | omitted; defaults to `[8, 64]` | 1 |
| `LUTB_BLOCK32` | `[1, 32]` | 16 |

The second preset stores one scale for each 1×32 sub-block. For other scale
layouts, set `sub_block_structure` to a two-dimensional shape that divides the
tile dimensions. For example, `[2, 32]` describes a 4×2 grid of scale blocks,
or eight scales per tile. The codebook remains shared by the whole 8×64 tile.

For a custom layout, provide the sub-block geometry in `QuantizationArgs`:

```python
import torch

from compressed_tensors.quantization import QuantizationArgs

args = QuantizationArgs(
    num_bits=3,
    type="codebook",
    strategy="block",
    block_structure=[8, 64],
    sub_block_structure=[2, 32],
    scale_dtype=torch.uint8,
    symmetric=True,
    dynamic=False,
)
```

For a weight shaped `[N, K]` divisible by 8 and 64, the packed indices have shape
`[N/8, K/64, 192]` and the codebooks have shape `[N/8, K/64, 8]`. The single-scale
preset stores scales as `[N/8, K/64]`; multiple scales add a trailing axis, so
`LUTB_BLOCK32` stores them as `[N/8, K/64, 16]`. Leading dimensions are preserved
for batched weights.

## Applying a preset to a model

Use a preset name as a `QuantizationConfig` group. This example applies single-
scale LUT-B to linear layers; adjust `targets` and `ignore` for the model being
compressed.

```python
import torch
from transformers import AutoModelForCausalLM

from compressed_tensors.compressors import ModelCompressor
from compressed_tensors.quantization import (
    QuantizationConfig,
    apply_quantization_config,
)

model = AutoModelForCausalLM.from_pretrained(
    "your-model",
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",
)

config = QuantizationConfig(
    config_groups={"LUTB": ["Linear"]},
    ignore=["lm_head"],
)
apply_quantization_config(model, config)

compressor = ModelCompressor.from_pretrained_model(model)
compressor.compress_model(model)
output_dir = "./your-model-LUTB"
model.save_pretrained(output_dir)
compressor.update_config(output_dir)
```

Use `"LUTB_BLOCK32"` in `config_groups` to select one scale per 1×32 sub-block.
The resulting checkpoint uses the `lut-b` compression format and stores the
packed index tensor as `weight_packed`, the E4M3 codebook as `weight_codebook`,
and E8M0 scales as `weight_scale`.

## Quantizing individual weights

The codebook APIs are useful when fitting a weight directly or when supplying
importance values from a calibration method. The default center fit uses dynamic
programming. `importance` weights the squared quantization error during fitting;
it must be finite and non-negative, and can be a per-column vector or have the
same shape as the weight.

```python
import torch

from compressed_tensors.quantization import (
    calculate_codebook,
    codebook_dequantize,
    codebook_quantize,
    preset_name_to_scheme,
)

args = preset_name_to_scheme("LUTB", ["Linear"]).weights
weight = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda")
importance = torch.ones(weight.shape[-1], device=weight.device)

codebooks, scales = calculate_codebook(
    weight,
    args,
    importance=importance,
)
packed = codebook_quantize(weight, codebooks, scales, args)
reconstructed = codebook_dequantize(packed, codebooks, scales, args)
```

`calculate_codebook` is the codebook counterpart to `calculate_qparams`; it
fits codebooks and scales. `codebook_quantize`, `codebook_dequantize`, and
`fake_codebook_quantize` only consume already-fitted codebooks and scales.
`fake_codebook_quantize(weight, codebooks, scales, args)` performs quantization
followed by dequantization and returns a tensor in the input dtype.

## Scale fitting options

Scale fitting controls belong to the quantization call, not `QuantizationArgs`,
because they describe how to find a representation rather than the stored
format. `calculate_codebook` accepts `scale_fit_iterations`:

| Value | Behavior |
| ---: | --- |
| `0` | Fit codebook centers once at the initialized scale; do not refine scales. |
| `1` | Fit provisional centers, search scale exponents over ±2, then fit centers again. |
| `2` or greater | After the initial ±2 search, perform `scale_fit_iterations - 1` additional ±1 scale searches and center fits. |

If omitted, the default is `0` for one scale per tile and `1` for multiple
scales. Supplying `scales` fixes them during fitting; no scale search is run.
The iteration setting is not serialized in the quantization configuration.

The low-level `calculate_lut_b_codebook`, `quantize_lut_b`,
`dequantize_lut_b`, and `fake_quantize_lut_b` helpers are also available from
`compressed_tensors.quantization.utils` when working directly with the LUT-B
storage representation. The low-level quantize and fake-quantize helpers also
require explicit codebooks and scales; only `calculate_lut_b_codebook` fits.

LUT-B describes the checkpoint representation. Inference requires a runtime
that implements the `lut-b` format and the scale layout used by the checkpoint.
