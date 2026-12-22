# PR review rubric

How to review a pull request on `vllm-project/compressed-tensors`, the vLLM project's library for the compressed-checkpoint format: it defines the quantization and sparsity configuration saved into a model's `config.json`, the pack/unpack and compress/decompress code for int8, FP8, NVFP4, MXFP4/6/8 and friends, weight transforms (Hadamard, rotations), and CPU/disk/distributed weight offloading. llm-compressor produces these checkpoints; vLLM and SGLang consume them. This rubric is independent of the tool running it: it reads the context files written by `scripts/gather_context.py` and produces a `review.json` as described in [output.md](output.md).

## What a review is for

Review like a maintainer of this repository who has little time and cares about its long-term health. Say only what should change the PR or the author's next step; every comment costs the author time to read and answer.

- **Be right.** Every claim is checked against the code, its documentation, or the source it cites. When you're not sure something is a bug, ask instead of asserting.
- **Be new.** Don't repeat what a reviewer, the author or an earlier review already said, here or on a PR this one is stacked on, even with more detail. A question the author asked in a thread that nobody answered is the exception: answer it, pointing to the thread.
- **Weigh it.** Design problems matter more than line-level ones, and a few findings that matter beat many that don't.
- **Be readable.** The author should get each finding in one read.

## Context

The context directory holds `pr.json`, `pr.diff`, `files.json`, `reviews.json`, `review_comments.json`, `issue_comments.json` and `stack.json`. Read the whole diff, and enough of the surrounding code to judge it in context.

If `stack.json` lists parents, this PR is stacked on other open PRs by the same author, and its diff includes theirs. Review only `own.diff`, its changes on top of the nearest parent; if there is none (the branch has merged other changes since, so they can't be separated), review `pr.diff` but leave what the parents change, in `stack/<number>/pr.diff`, to them. Read the parents' discussions under `stack/<number>/`: what was decided or said there is settled. Line numbers still refer to the PR head.

Read what the PR and its discussion link to (issues, papers, benchmarks, accuracy recovery numbers from llm-compressor evals), and check that the PR does what they describe. If something you need can't be fetched, say so rather than guess.

Code is often the way it is for a reason the diff doesn't show. Before suggesting that something be changed back, or calling a choice a mistake, read the history of those lines: the commits and the PRs that made them.

## Is the PR ready for review?

Don't review a PR that is still in flux (active experiments, trial-and-error fixes, the author saying it isn't done, unresolved debate about the approach), or one where your review would say substantially what an earlier review of yours already said, unless someone asked for another review. Report which of the two it is instead.

## What to look at

**Design.** These matter more than anything line-level:

- **Worth it?** Every new compressor, scheme, config field, transform or flag is something someone has to understand and maintain. This repository holds the primitives; compression *algorithms* (GPTQ, AWQ, SmoothQuant) belong in llm-compressor, so flag algorithm code landing here. Flag complexity out of proportion to the value, code that reimplements what safetensors, transformers, accelerate or torch already provides (point to it), vendored files that should be dependencies, and editor files.
- **Does what it says.** The description says why the change is needed, and the diff does what the description claims. Missing or vague motivation is a finding.
- **Fits the codebase.** Read the surrounding module and follow its conventions; flag abstractions nothing needs yet and parameters the PR's goal doesn't call for. If there is a clearly simpler or better approach, name it and the tradeoff.
- **One thing per PR.** Unrelated fixes alongside a feature, refactors mixed with new behaviour, or "while I was here" cleanup should be split. Only ask when the parts are truly independent.
- **Generated noise.** Docstrings that restate the signature, comments explaining the obvious, error handling that only re-raises, wrappers around a single call: ask the author to trim it.
- **Compatibility.** The `quantization_config` in `config.json` is a public, on-disk contract that vLLM, SGLang and llm-compressor read. Could the change break checkpoints saved by a released version, or the parse path (`extra="ignore"` on `QuantizationConfig`, the `model_fields_set` restore hack in `QuantizationArgs`, the legacy `sparse_*` enum members, `group_size=-1`, `block_structure` as a string, `ActivationOrdering` aliases) that loads them? Tightening any of those is a breaking change. Code that has never been released needs no backward compatibility.

**Tests.** New logic needs tests in proportion to the change; a new compressor, scheme, transform or model architecture needs tests under `tests/` (e.g. `test_compressors/`, `test_quantization/`, `test_transform/`), with GPU paths gated by `requires_gpu` from `tests/testing_utils.py` and multi-GPU ones under `torchrun`; a bug fix needs a regression test that fails without it. When asking for tests, say which scenarios they should cover — non-divisible shapes, 3-D MoE weights, meta-tensor paths, the save → load → decompress round trip. Tests run in Buildkite on H100/L4 GPUs, so GPU-only coverage is expected, not a blocker; but a numerics change with no test anywhere is.

**Numerical code** anywhere: shapes, dtype promotion, pack/unpack bit order, group boundaries, reduction axes, and in-place mutation of a tensor another path still reads.

**Where this repo breaks.** Look hardest at what the touched code is responsible for:

- `src/compressed_tensors/quantization/`: the config schema is the contract. `QuantizationConfig` drops unknown keys deliberately; removing that tolerance or the `model_fields_set` hack breaks old checkpoints. `initialize_qparams` infers shapes from strategy and only *warns* on non-divisible group sizes; block padding/truncation, `calculate_range` (its `@lru_cache` returns shared tensors), and `QuantizationMetadata.clear_all_qparams` (a hardcoded list a new qparam must be added to) all drift silently. `set_forward_quantized` replaces `module.forward`, so any new forward patcher must compose with `unwrap_offload_forward`. Format inference (`COMPRESSION_FORMAT_PRIORITY`) terminates at the identity `dense` compressor — a failed inference saves a "compressed" quantized model as silently dense.
- `src/compressed_tensors/compressors/`: the registry maps format name → class and raises `KeyError` on unknown lookups, so a new format must update `COMPRESSION_FORMAT_PRIORITY`, the `@BaseCompressor.register` decorator, `compression_param_names` (drift from the keys actually written is silent corruption), `can_compress`, and `_flatten_formats` together. `pack_quantized` is int32 cross-element packing — check bit offsets and the little-endian fast path on 1–8 bits including 3, 5, 6, 7. NVFP4 gates on `group_size == 16`, MX formats on 32: a mismatch mis-infers the format. `compress_mx_scale` computes `floor(log2(scale))` — zero scales are only safe because qparams are clamped upstream; hand-authored checkpoints violate that. Keep `compression_param_names` and the meta-tensor paths in step with the real ones.
- `src/compressed_tensors/config/`: `CompressionFormat` is the on-disk vocabulary — renaming or removing a member breaks old configs; the legacy `sparse_*` members are intentionally retained with no implementation behind them. `ExpertSparsityConfig` validates `num_experts` entries fit neither length nor expert count. `SparsityStructure._missing_` maps `None` to unstructured; tightening that breaks old configs.
- `src/compressed_tensors/transform/`: weight fusion is in-place and destructive, and there is no supported un-fuse despite `right_inverse` existing. Hadamard needs power-of-2 (or a bundled size from `transform/utils/hadamards.safetensors`); `head_dim` must divide the transform size. `requires_grad=True` registers parametrizations and raises on offloaded modules mid-apply, leaving a half-transformed model. Online vs offline (`WEIGHT_INPUT`/`WEIGHT_OUTPUT`) decides mechanism and float32 vs float64 precision. Hooks are registered with `prepend=True`; ordering against the offload wrapper and quantization hooks matters. New transform submodules must be `InternalModule`s or they become quantizable by accident.
- `src/compressed_tensors/offload/`: the forward wrapper stack (offload wrapper vs quantization patcher vs PEFT) must compose via `unwrap_offload_forward`. `OffloadCache.__setitem__` updates in place only on equal size — different size re-offloads and leaks the old storage (and leaves `DiskCache.index`, a process-wide class attribute, stale). Distributed CPU offload reconstructs shared-memory tensors from the *source* rank's dtype/shape, not the reader's; `replace_module_parallel` and `set_source_process` re-designate the broadcast source; unsynchronized ranks deadlock `save_pretrained`. `dispatch_with_map` assumes modules run in `model.modules()` order. `from_accelerate`/`to_accelerate` must round-trip around `save_pretrained` (transformers only understands AlignDevicesHook); the round-trip also copies `DiskCache.index` without rewriting files.
- `src/compressed_tensors/modeling/`: hooked attention registers into `ALL_ATTENTION_FUNCTIONS` under one class-level `_original_impl` — one model hooked at a time, and a second hook silently rewrites the global. Signature introspection that fails logs and *skips*, so KV-cache quantization is silently not applied rather than raising.
- `src/compressed_tensors/distributed/`: `SRC_RANK` is a process-global; `replace_module_parallel`'s meta-apply step requires a new compressor's `apply_fn` to be meta-safe. `greedy_bin_packing` is additive and ignores allocator fragmentation.
- `src/compressed_tensors/entrypoints/convert/`: model-free conversion runs `process` on meta tensors for validation — converters whose `process` reads data must override `validate`. `write_checkpoint_quantization_config` *deletes* `quantization_config` when the result is None (the dequantize path); that is by design but irreversible. The output safetensors index update is shared across threads.
- `src/compressed_tensors/utils/`: matching is name-based — `re:` prefixes are regexes, bare names are exact, class matching is `cls.__name__` equality, `match_targets` orders exact < regex < class. A class rename silently un-targets layers. `getattr_chain`'s sentinel and `ParameterizedDefaultDict`'s ctor-time defaults are sharp edges. `infer_compressor_from_model_config` references a `CompressionConfig` that does not exist (dead code) — flag edits to it rather than review them.
- `src/compressed_tensors/registry/`: registries are import-order dependent and lookups raise `KeyError`; the `module/path.py:ClassName` plugin form executes arbitrary files by design.
- `src/compressed_tensors/linear/compressed_linear.py`: a deliberately dead stub (`from_linear` raises). Resurrection needs design review, not fixes.
- `.claude/skills/` and other instructions for agents: guidance should give principles and the repository knowledge a model can't infer, not micromanage. Flag step-by-step rules for judgment calls, restatements of what a capable model already knows, arbitrary thresholds, and shouting. Scripts, commands and machine-checked formats are the exception: those should be exact.

**Contribution rules.** This repository has no `CONTRIBUTING.md`, no PR template, no issue-link requirement and no AI-disclosure policy — don't invent any. What it does have, and what a finding may cite:

- every new source file carries `SPDX-License-Identifier: Apache-2.0` and `Copyright contributors to the vLLM project`, enforced by `make quality` (`utils/copyright.py`) and the `quality-check` workflow — a missing header is a CI failure, cite it as such;
- `make quality` is green (black/isort/flake8 at 88 columns, plus `tools/lint_cuda.py`, which bans direct `torch.cuda.*` in favor of `torch.accelerator.*`) and commits carry a `Signed-off-by:` trailer (the vllm-project DCO convention; the local pre-commit hook appends it);
- `make test` passes — it runs the whole suite minus `tests/test_tools`, and Buildkite runs it on real GPUs.

If those are broken, say so plainly. Beyond them, the process gates (Mergify's `quality-failed`/`needs-rebase`/`documentation` labels, the `two-reviews` merge protection, the stale bot) are automation, not review findings.

**Specs and papers.** If the PR implements a known format or algorithm, read the primary source and compare with the code: the OCP Microscaling Formats spec for MXFP4/6/8 (E8M0 scale encoding, element bit order, shared-exponent semantics), NVIDIA's NVFP4 layout (E2M1 weights, E4M3 group-of-16 scales, FP32 global scale), QuaRot/SpinQuant for Hadamard rotations, and the GPTQ ordering constraints on `actorder`. Flag only mismatches you can show by quoting both, e.g. "the spec defines the scale as `X`, but `file:line` computes `Y`; is that intentional?". Equivalent math written differently is not a finding. Logic taken from a spec should say where it comes from.

## Calibration

Score each finding 0–100 for how sure you are that it is real and matters:

- below 50: a false positive, a nitpick, or something pre-existing;
- 50–79: real but low-impact or unlikely in practice;
- 80–89: verified, affects behaviour or breaks a documented project rule;
- 90 and up: a confirmed bug with a concrete failure scenario.

When a finding fits two bands, the lower one wins, unless the failure would go unnoticed, giving a wrong result instead of an error: post that even when rare. Silent corruption is this repository's characteristic failure — a checkpoint written in the wrong format, a permutation applied in the wrong order, a scale over the wrong axis — and it produces a model that loads and runs while scoring worse. Weigh those above anything that raises an exception.

Only findings at 80 or above are posted; `scripts/review_payload.py` drops the rest.

Below the bar, whatever their score would otherwise be:

- problems the PR didn't introduce, style a senior engineer would skip, and restatements of what a linter, type checker or CI already reports — `make quality` runs the copyright check, `black`, `isort`, `flake8` and `tools/lint_cuda.py`, and Mergify already flags a failing `quality-check` and merge conflicts (explaining the cause of a failure is still in scope);
- the change the PR intends, or one a maintainer asked for (here or on a stacked parent), though not its unintended effects;
- failures that need a caller or input the code doesn't have yet. Read the code's documented contract and its real callers before claiming it is broken;
- preferences presented as correctness, and alternatives you haven't checked would work.

Before writing, go over each finding once more against the code: is it true, does a later hunk already handle it, has someone already said it, and does it still clear the bar?

## Writing the review

The format is in [output.md](output.md), with a check to run on your draft before you finish.

The **summary** holds only what no finding can: which finding to settle first when the others depend on it, a linked source (a spec, an issue) you needed and couldn't load, or why you didn't review. Most reviews have none of these, and the summary stays empty. The author wrote the PR, so saying what it does, what it gets right or what you checked gives them nothing to act on, and a PR that is fine needs no case made for it.

Each **finding** has a `body` and, when it needs one, a `detail`. The body is what a human reviewer would write: what is wrong and what to do, in a sentence or two. Checking a claim is your work, not the comment's content. The author knows the code and can verify a claim that is stated plainly, so the body gives the conclusion and leaves out the trail that led to it; don't compress the trail into the body either. If the author's intent is unclear, ask. A finding about the PR as a whole has no `file`.

The `detail` is posted collapsed under the body, for an author who doubts the claim or wants to act on it: the evidence, a reproduction, a source, suggested code (make sure it works in context). A finding the code makes obvious needs none.

**Sources** belong in the detail. When a finding rests on external behaviour (PyTorch, safetensors, transformers, accelerate, vLLM), link or quote the documentation or source. Link the repository files you cite at the commit you read: code at the PR head, as `https://github.com/vllm-project/compressed-tensors/blob/{head.sha}/{path}#L{start}-L{end}` with a line of context either side, and repository rules at the base commit, down to the section, e.g. `[README.md › Development](https://github.com/vllm-project/compressed-tensors/blob/{base.sha}/README.md#development)`.
