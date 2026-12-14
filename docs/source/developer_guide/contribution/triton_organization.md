# Organizing Triton operators and their references

[RFC #25491](https://github.com/vllm-project/vllm-ascend/issues/25491) proposes
a common layout for existing Triton operators and a matching way to browse
their reference pages. This proposal describes how to migrate one operation
at a time. The [Triton contribution guide](triton_operators.md) describes
the requirements for submitting an operator today.

## Decide what belongs together

Start at a production call site. Follow imports, registered overrides and
dispatch conditions to the Python entry point, then follow its launches to
the kernels. Use the fully qualified entry point to identify the operation.
A wrapper that launches several kernels can still implement one operation.
Keep private JIT helpers with their callers and exclude them from the
operator count. Record shared kernels as dependencies of each entry point.

The [package inventory](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/ops/triton/README.md)
lists modules, including utilities. A module can provide several operations.
For example, a contributor looking for `bincount` should be able to find it
by name even when it shares an implementation file with `apply_penalties`.

Classify by the result the caller consumes. For example, a suffix scan
reduces packed integers, but the result selects a speculative draft, so
it belongs to speculative decoding. A cache scatter writes persistent KV
state even when the payload is quantized. Classify it under cache writes.
Use the [functional inventory](../operator_reference/triton/index.md#classification-by-function)
to check neighboring entries. A caller identifies the integration point.
The implementation path identifies where to review the launch contract.

Choose a directory under `vllm_ascend/ops/triton/` by the work the operation
performs. Reuse existing functional directories first.

| Operation | Directory | Policy retained by the caller |
| --- | --- | --- |
| Selected-token log probabilities | `sample/` | Which token IDs to score |
| Speculative acceptance | `spec_decode/` | Which decoding strategy to use |
| Pooling projected C2 pairs | `compressor/` | How to project model inputs and schedule context parallelism |

For an operation used by multiple models, identify the contract they share
before choosing an owner. Keep scheduling, model-specific decisions and
result assembly in the caller. Place the wrapper, its kernel definitions,
launch constants and tuning configurations together. Check the target
directory's CODEOWNERS when moving files across ownership boundaries.

## Example migration: selected-token log probabilities

In the selected-token path, `compute_topk_scores` supplies logits and token
IDs to `compute_token_logprobs`. The wrapper converts token IDs to INT64,
allocates an FP32 result and launches `_topk_log_softmax_kernel` with one
program per row. The output has one column per requested token.

[PR #25492](https://github.com/vllm-project/vllm-ascend/pull/25492) illustrates
the proposed boundary. Move the wrapper and its launch logic to `sample/`.
Keep the choice of scoring path, rank calculation and result assembly in
the runner. Verify the row strides, vocabulary tile, selected-token tile
and launch options against the original call. A change to how ranks are
computed can be reviewed separately.

## Decide whether to move, share or retire code

A matching name or a missing direct call is only a starting point for review.

1. **Move** an implementation when the entry point and behavior stay the same.
   Update imports, override targets, mock paths, tests and inventory links in
   the same change. Check the registered callable and its signature.
2. **Share** an implementation only after comparing input layouts and strides,
   output types, accumulation precision, in-place updates, hardware support
   and specialization. Separate consolidation from relocation. Compare both
   paths on the affected shapes under the [operator quality bar](operator_quality_bar.md).
3. **Retire** an implementation after checking indirect dispatch, optional
   dependencies, model-specific paths and fallbacks. For example, replacing
   a single output kernel with an Ascend C call does not establish that the
   surrounding prefill pipeline is unused. If reachability is uncertain,
   record the unresolved path before deleting code.

Remove tests and reference helpers dedicated to a retired entry point.
Keep shared tests that exercise surviving paths. For a stateful operation,
check both the returned tensor and the updated state. Test graph replay
with changed inputs when the production caller captures the operation.

## Keep the reference aligned with the implementation

[Child RFC #22565](https://github.com/vllm-project/vllm-ascend/issues/22565)
covers the reference template, index and page migration. Use the same
functional categories for browsing code and documentation, and keep an
alphabetical lookup by callable name. Both views can link to the same page.

### Migrate a reference page

1. Identify the callable, its implementation and a production caller or
   override binding. For example, the [suffix ingestion wrapper](../operator_reference/triton/launch_suffix_ingest.md)
   writes the index used by [draft finalization](../operator_reference/triton/launch_suffix_finalize.md).
   The internal lookup helper has no independent reference entry.
2. Check that the page describes the current inputs, returned values,
   modified buffers and constraints. Preserve source attribution, tests,
   hardware limits and historical results. Split shared descriptions only
   after identifying which contract owns each section.
3. Put the page in `docs/source/developer_guide/operator_reference/triton/`.
   Use the lowercase callable name for the filename and retain the original
   spelling in the heading. Include the class for a method. Resolve
   name collisions before moving the page.
4. Add the callable to the [alphabetical index](../operator_reference/triton/index.md)
   and its functional group in `mkdocs.yml`. The directory stays flat so that
   a change in grouping preserves the URL. Update the package inventory,
   fix incoming links and leave a link at the former location.
5. Check both documentation builds. Search for the callable, follow the
   links to its source and caller, and check links from related operators.
   Keep unresolved entries in the package until their ownership is clear.
