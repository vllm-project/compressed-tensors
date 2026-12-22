# Review output format

A review is one `review.json` file. `scripts/review_payload.py` checks it and turns it into a GitHub review.

```json
{
  "version": 1,
  "model": "<the model that wrote this review>",
  "pr": 1234,
  "summary": "",
  "findings": [
    {"confidence": 90, "file": "src/compressed_tensors/quantization/lifecycle/forward.py", "line": 56, "body": "This recomputes the scale the calibrator already stored; use `obs.min_val` and `obs.max_val` instead."},
    {"confidence": 85, "file": "src/compressed_tensors/compressors/mxfp4/base.py", "start_line": 40, "line": 44, "body": "The packed weights are written back in pre-permutation order, so a packed checkpoint reloads with scrambled groups. Write them after `reorder_weights`.", "detail": "`apply_weights` on line 42 packs `layer.weight` before `reorder_weights` runs; with `actorder` the two orders differ, and the saved safetensors round-trips to a different layout than the in-memory module."},
    {"confidence": 80, "body": "The new source files are missing the `SPDX-License-Identifier: Apache-2.0` + `Copyright contributors to the vLLM project` header that `make quality` checks ([README.md › Development](https://github.com/vllm-project/compressed-tensors/blob/{base.sha}/README.md#development))."}
  ]
}
```

- `pr` is the number of the PR in the context directory; a review for any other PR is refused.
- `model` is the name of the model that reviewed the PR, as that model is known to its users; it is named in the review footer. Leave out any routing or gateway prefix in front of the name. A draft without a `model` is refused.
- `summary` is markdown and usually empty: it holds only what no finding can (see the rubric). It is posted only when at least one finding survives.
- `body` is markdown: the comment as the author first reads it. `detail` is optional markdown, posted under the body in a collapsed section (see the rubric for what goes where).
- A finding about the PR as a whole (description, checks, splitting) has no `file` or `line`. It goes into the review body.
- `confidence` is the 0–100 score from the rubric. Findings below 80 are dropped, PR-wide ones included.
- `file` is the path as it appears after `+++ b/` in the diff.
- `line` is the line number in the new version of the file, counted from the `+N` of its `@@ -M,K +N,L @@` hunk header over context (` `) and added (`+`) lines only. Removed (`-`) lines have no new-file number and can't carry a comment.
- `start_line` is optional and marks a range ending at `line`. Both lines must be in the same hunk.
- A finding whose lines aren't commentable is not lost: it is appended to the review body with its location.

Before you finish, check the draft and fix what it reports (`scripts/` is next to this `references/` directory):

```bash
python3 scripts/review_payload.py review.json <context_dir> --check
```

It validates the format and measures each body that would be posted: at most 50 words, and no sentence over 30. A body over that is carrying its reasoning, which belongs in `detail`. Exit status 3 means no finding reaches the confidence bar, so there is nothing to post.

The review is always posted as a comment. It never approves and never requests changes; a maintainer makes that call.
