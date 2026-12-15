# PR #902 review

Reviewed https://github.com/vllm-project/compressed-tensors/pull/902 at
`ef0943934eddb5339a1f1a4cc1233c7f6bda7dbc`, checked out as `review/pr-902`.
The diff against the merge base with `origin/main` adds six files/changes,
528 lines. No tracked files were edited for this review.

## What it does

Adds `FP8Converter` to the existing checkpoint conversion API. This converts
Hugging Face checkpoints using `quant_method: "fp8"` into compressed-tensors
checkpoints while retaining the quantized weight payloads. Unlike
`FP8BlockDequantizer`, it does not expand weights into BF16/FP32.

`from_pretrained` reads config.json directly, including the existing nested
text_config/compression_config lookup, so it does not require a registered
Transformers architecture. It reads safetensors headers to identify FP8 weights
and FP4 weights packed into int8/uint8, then generates target patterns.

- FP8: keep the weight; rename `weight_scale_inv`/`scale` to `weight_scale`;
  promote typed E8M0 scales to FP32; emit a `float-quantized` block scheme.
- FP4: rename `weight` to `weight_packed`, reinterpret int8 bytes as uint8,
  encode scales as E8M0 exponent bytes; emit an `mxfp4-pack-quantized` scheme
  with weight group size 32.
- Emit dynamic FP8 activation quantization, a mixed-precision top-level format
  when both kinds are present, and compressed quantization status.
- Add the `F8_E8M0` safetensors dtype mapping, a CPU conversion example for
  DeepSeek-V4.1-Flash-1017, and four config-loading tests.

The intended benefit is retaining compressed storage while enabling compressed-
tensors/LLM Compressor workflows such as quantized-forward calibration and
selective requantization. It is not itself a new calibration or quantization
algorithm.

## Findings

### 1. [P2, conditional] Target generalization can turn FP8 weights into FP4 payloads

`src/compressed_tensors/entrypoints/convert/converters/fp8_helpers.py:104`

Every numeric substring is replaced, including projection digits such as `w1`
and `w2`, as well as layer/expert indices. Distinct precision assignments can
therefore collapse into the same target pattern. For example, a checkpoint with
FP8 `model.layers.0.ffn.experts.0.w1` and FP4
`model.layers.0.ffn.experts.0.w2` produces identical FP8 and FP4 patterns ending
in `w\d+`. `process` gives FP4 matches priority and renames the FP8 tensor to
`weight_packed` while keeping its FP8 dtype; its scale is also encoded as FP4.
The resulting config targets the same modules with incompatible schemes.

This is conditional on heterogeneous precision assignments along names that
the wildcard collapses; the review does not establish that the provided
DeepSeek example has such assignments. The reproduction uses a synthetic
checkpoint; no affected supported real checkpoint has been established, so the
initial P1 rating was too strong. Keep exact names or only generalize
after checking that every matching weight has the same precision and that
the FP8/FP4 groups are disjoint. Avoid generalizing digits inside projection
names.

Reproduction: `test_generalized_targets_keep_mixed_projection_precisions_separate`.

### 2. [P2, conditional] Raw uint8 FP8 scale exponents are treated as multipliers

`src/compressed_tensors/entrypoints/convert/converters/fp8_helpers.py:115`

`encode_fp8_scale` decodes typed `torch.float8_e8m0fnu` values, but passes raw
uint8 exponent bytes through unchanged. For an FP8 weight of 1 and an E8M0
scale byte of 127, the source represents `1 * 2**(127-127) = 1`. The converted
checkpoint instead dequantizes to 127. The installed Transformers
`Fp8Dequantize` explicitly supports and decodes this uint8 representation.

Decode uint8 exponent scales into FP32 for FP8 weights, or reject this source
encoding before writing a converted checkpoint. This is conditional on uint8
scale storage; typed E8M0 input passed the numerical checks. The numerical
reproduction uses synthetic tensors compared against the installed Transformers
reference dequantizer; no affected real checkpoint has been established. The
initial P1 rating was too strong without establishing that input scope.

Reproduction: `test_fp8_uint8_exponent_scales_preserve_values`.

### 3. [P2, conditional] FP4 float scales are rounded without requantizing weights

`src/compressed_tensors/entrypoints/convert/converters/fp8_helpers.py:132`

For ordinary floating-point FP4 scales, `floor(log2(scale))` silently changes
any positive scale that is not a power of two. A packed FP4 value of 1 with
source scale 1.5 becomes 1.0 after conversion, a 33% error. There is no weight
adjustment to compensate. Transformers accepts floating-point scales for FP4
experts, and the PR explicitly implements this fallback.

Validate that scales are representable as E8M0 and reject incompatible ones,
or implement an explicit lossy requantization path. Do not present this branch
as a lossless format conversion. Power-of-two FP32 input passed the checks.
The reproduction uses synthetic non-power-of-two scales. Transformers supports
FP4 experts with FP32 scales, but no affected real checkpoint with such scale
values has been established, so the initial P1 rating is revised to conditional P2.

Reproduction: `test_fp4_float_scales_preserve_values`.

### 4. [Set aside by user] Static activation configs are changed to dynamic

Excluded from actionable findings at the user's request: the intended workflow
recalibrates activations, so preserving the source activation quantization is
not a requirement for this review. The technical behavior below is retained
for reference.

`src/compressed_tensors/entrypoints/convert/converters/fp8.py:190`

`from_pretrained` does not inspect `activation_scheme`, and the output always
specifies dynamic group activation quantization. An accepted source config
with `activation_scheme: "static"` is therefore changed; its `activation_scale`
tensor is also left under the old name instead of becoming CT's `input_scale`.
Preserve the source activation scheme and scale, or reject static inputs.

Reproduction: `test_static_activation_quantization_is_preserved`.

### 5. [P2] Explicit per-tensor weight quantization becomes block quantization

`src/compressed_tensors/entrypoints/convert/converters/fp8.py:88`

`weight_block_size: null` is meaningful in Transformers: it selects per-tensor
weight quantization and a scalar weight scale. The `or (128, 128)` expression
treats it as an omitted field, and the converter emits a block scheme for the
unchanged scalar scale. Distinguish an absent field from explicit null and
support per-tensor input, or fail early because this converter implements
block quantization.

Additional verification: a 256x256 per-tensor checkpoint completes conversion
with a scalar `weight_scale`, while a layer initialized from the emitted block
scheme expects shape [2, 2]. Loading that state dict into the initialized layer
raises a weight_scale size mismatch. Direct compressor decompression can still
broadcast the scalar correctly, so this is a metadata/loader compatibility issue,
not a demonstrated numerical error on every loading path.

Real config examples checked during follow-up:

- Mistral's own [Ministral-3-3B-Instruct-2512 config](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512/blob/main/config.json)
  sets `quant_method: "fp8"` and `weight_block_size: null`.
- [context-labs/neuralmagic-mistral-nemo-12b-instruct-FP8](https://huggingface.co/context-labs/neuralmagic-mistral-nemo-12b-instruct-FP8/blob/main/config.json)
  uses `quant_method: "fp8"` and omits `weight_block_size` altogether.
- Omission has loader-specific semantics: Transformers FineGrainedFP8Config
  defaults to [128,128]; vLLM Fp8Config defaults to None/per-tensor. It is not a
  universal instruction to infer the block dimensions from shapes.
- Transformers' Fp8Dequantize separately infers per-tensor block dimensions from
  unpacked weight and scale-grid shapes when the dimensions divide exactly.

These examples establish real per-tensor/omitted config formats. Their weight
headers and full conversion have not been checked, so they do not establish
that these real models hit exactly the synthetic reproduction's loading path.

Reproduction: `test_per_tensor_weight_quantization_is_preserved`.

### 6. [P2] Validation cannot detect the residual scales it describes

`src/compressed_tensors/entrypoints/convert/converters/fp8.py:164`

`process` removes scale aliases from every targeted module. `validate` then
checks for residual scale aliases only on those same targeted modules, so
untargeted/orphan scales are never reported. A checkpoint can retain foreign
quantization parameters while its original config is replaced with CT's.
Check residual scales on all non-ignored modules, matching the existing
FP8BlockDequantizer validation behavior.

Follow-up end-to-end reproduction used two valid FP8 modules, with a manually
configured target list selecting only the first. Validation passed, conversion
completed, and the output still contained the second module's
`weight_scale_inv`. Its new compressed-tensors config targeted only the first
module, so it no longer described the second module's source quantization.
This establishes a missing validation guard for incomplete targets; it does not
establish that from_pretrained misses modules in an ordinary supported checkpoint.

Reproduction: `test_validate_rejects_untargeted_scales`.

## Verification

Commands use `PYTHONPATH=src` to ensure the PR checkout is tested; the existing
virtual environment otherwise imports an installed compressed-tensors copy.

```bash
PYTHONPATH=src .venv/bin/python -m pytest \
  tests/test_entrypoints/convert/test_convert_checkpoint.py \
  tests/test_entrypoints/convert/converters -q
# 146 passed, 2 skipped

PYTHONPATH=src .venv/bin/python -m pytest \
  .pr-review/test_pr_902_review.py -q --tb=short
# 6 failed, 2 passed
```

The six additional failures are deliberately written as expected-correctness
assertions to reproduce the six cases above. The activation case has since been
set aside by the user and is not an actionable finding. The two passing cases run a
mixed FP8/FP4 checkpoint through actual CPU checkpoint conversion and decompress
both groups, comparing against Transformers' CPU reference dequantizer. They
cover FP32 power-of-two scales and typed E8M0 scales.

Logs: `pr-902-upstream-tests.txt` and `pr-902-review-tests.txt` in this directory.
Environment: Python 3.13.15, torch 2.14.1+cu130, transformers 5.21.0,
safetensors 0.8.0. No CUDA device was available. No full-size DeepSeek checkpoint
conversion, GPU inference, or calibration was run. Request changes before merge.
