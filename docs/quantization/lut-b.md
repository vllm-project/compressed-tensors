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

## Fitting and using codebooks

Compressed-tensors defines the LUT-B format, allocates format-shaped qparam
slots, and provides encode/decode operations. It does not fit codebooks or
scales. LLM Compressor supplies the fitting observers: `codebook_mse` minimizes
unweighted reconstruction error, while `codebook_imatrix` weights the error by
input activation importance and requires calibration data. The selected
observer populates `weight_codebook` and `weight_scale` before compression.

Once codebooks and scales have been fitted by a higher-level quantization
framework, the CT APIs consume those tensors directly:

```python
from compressed_tensors.quantization import (
    codebook_dequantize,
    codebook_quantize,
    preset_name_to_scheme,
)

args = preset_name_to_scheme("LUTB", ["Linear"]).weights
packed = codebook_quantize(weight, codebooks, scales, args)
reconstructed = codebook_dequantize(packed, codebooks, scales, args)
```

`fake_codebook_quantize(weight, codebooks, scales, args)` performs encode and
decode and returns a tensor in the input dtype. The fitting algorithm and its
iteration settings belong to the quantization framework, not the serialized
format configuration.

LUT-B describes the checkpoint representation. Inference requires a runtime
that implements the `lut-b` format and the scale layout used by the checkpoint.
