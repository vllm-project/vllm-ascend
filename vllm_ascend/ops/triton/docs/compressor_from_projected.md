# compressor_from_projected

## Description

- **Function**: pool ratio-2 DeepSeek V4.1 FP32 projected values and scores into
  token-aligned BF16 rows. Optionally apply RMSNorm in the pooling kernel.
  Production caller: `DeepseekV41Compressor.pool_projected`.
- **Formula**: for each completed pair and feature j, `p_j = sum_i
  softmax(scores[:,j])_i * kv_ij`; materialize `b=bf16(p)`, then optionally
  `n = bf16(b * rsqrt(mean(b*b)+eps) * norm_w)`. Loaded bias adds a second
  boundary: `bf16(fp32(n) + norm_b)`.
- **Algorithm flow**: initialize output to zero or loaded bias; pool complete pairs using current projections,
  gathered predecessors or ring history; optionally normalize; publish only
  completion-token rows. Without gathered predecessors, update FP32 ring tails
  after pooling on the same stream. With them, the PCP caller owns later writes.
- **Supported modes**: NPU token-aligned ratio-2 path, with or without loaded
  normalization bias. The kernel does not depend on one device-specific
  arithmetic instruction or the indexer cache publication format.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| kv, scores | Input | [tokens,width] projections | FP32 | dense feature axis, row stride >= width |
| state_cache | Input/Output | [blocks,32,2*width] ring values/scores | FP32 | contiguous |
| metadata | Input | starts, lengths, output bases, input bases, block IDs | INT32 | contiguous [5,requests] |
| out | Output | caller-owned token-aligned output | BF16 | contiguous [tokens,width] |
| max_query_len | Attribute | request bound, <= tokens | int | scalar |
| num_cores | Attribute | positive grid bound | int | scalar |
| prev_rows | Input | optional gathered projections | FP32/None | contiguous [N,2*width] |
| prev_row_indices | Input | per-request predecessor indices | INT64/None | contiguous [requests] |
| norm_w | Input | optional normalization weights | BF16/FP32/None | contiguous [width] |
| norm_b | Input | optional loaded bias; requires norm_w | BF16/FP32/None | contiguous [width] |
| rms_eps | Attribute | finite positive epsilon when norm_w is supplied | float | scalar |

## Constraints

- All tensors share one device; nonempty kernel work requires NPU. Width is a
  positive power of two; state rows are 32. Bounds must fit the provided storage.
- prev_rows and prev_row_indices must be supplied together, or both be None.
  Block 0 is reserved; padding requests use zero length and zero block ID.
- Inputs/weights/bias are finite, and controls/predecessor indices are valid.
  The wrapper validates tensor metadata without reading contents on host.
- out is initialized to zero without bias, or broadcast bias with it.
  Incomplete-pair and padded rows retain this initialization, matching separate
  normalization of zero pooled rows followed by in-place bias addition.
  Inputs do not alias out/state. State mutation follows the ordering above.
- Both the BF16 pooling boundary before RMSNorm and the BF16 norm boundary
  before bias addition must be preserved.
- HEAD_DIM, KV_STRIDE, SCORE_STRIDE and algorithm/branch flags remain constexpr. The fused C2
  `rms_eps` and cache block bounds are runtime values; scheduler scalars
  suppress value specialization. `rms_eps` is passed as a float and does not
  need integer specialization controls. The legacy non-token-aligned path
  retains constexpr `EPS`; this C2 launcher fixes it to 0.0 and uses
  `rms_eps` for fused normalization. Norm/bias/PCP flags and pointer dtypes
  distinguish required variants. This patch does not change the separate
  `_cache_update_kernel` specialization policy.
- `DeepseekV41Compressor.__init__` registers `_C2_POOL_KERNEL` for ratio-2
  production owners, inside the runner's active model-construction window.
  `C2PoolKernel` derives from `AscendTritonJitKernel`. Its decorated launcher
  is shared by compile-only warmup and `compressor_from_projected` runtime
  calls; registration and warmup do not execute pooling or mutate state.
- Warmup covers the model width, both `HAS_PREV_ROWS` branches and both
  `FUSE_TOKEN_NORM` branches. Fused normalization covers BF16/FP32 weights;
  bias may be absent, BF16 or FP32. The non-fused dummy norm pointer is BF16
  and has no bias. The two production projection layouts (compact rows and
  split views with row stride 2*width) produce 28 logical keys per model width,
  not a measured backend compilation count. Predecessor pointers are `None`
  for the non-PCP signature. All tensor metadata represents aligned production
  buffers. Request/group counts and cache bounds remain dynamic, so they
  do not expand the compile-key domain. Grid size is supplied to both paths.
- This registration covers token-aligned ratio-2 pooling only. The legacy
  projection/pooling entry points and separate `_cache_update_kernel` keep
  their existing launch policies. Other row strides and unaligned input views
  can still compile lazily. Model callers using normalize=False omit norm_w and
  norm_b to preserve the upstream unnormalized-output contract.

## Origin and Differences

- **Origin**: existing token-aligned `_pool_kernel` and projected compressor.
- **Differences**: optional RMSNorm and loaded bias after the original BF16 pooling round-trip;
  no change to FP32 ring-state ordering or PCP ownership.
- **Accuracy reference**: existing `norm_w=None` pooling followed by native
  NPU RMSNorm and, when loaded, in-place bias addition. BF16 output uses rtol=atol=2^-6, >=99% passing combined
  tolerance and max absolute error<=1. State, inputs and padding require exact
  equality where semantics are unchanged. The original pooling implementation's
  independent reference tests must also be retained.

## Test Cases

```bash
python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_indexer_k_fusion.py -k c2
python -m pytest tests/ut/ops/test_indexer_k_fusion.py tests/ut/models/test_deepseek_v41_cache.py tests/ut/attention/test_dsa_v41_cp.py -q
python -m pytest tests/ut/model_executor/warmup/test_jit_warmup_c2_pool.py -q
python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_indexer_k_fusion.py -k c2 --dsv41-model-config /path/to/checkpoint/config.json
```

The test-only `--dsv41-model-config` loads actual head_dim and epsilon (along
with the indexer dimensions) from config.json or its text_config. The default
case is labelled interface-example. Device cases include
complete/incomplete pairs, odd start position, ring wrap and gathered predecessor
paths. Also retain full production PCP tests proving residual reads happen before
the caller's ring write, loaded bias and exactly-once normalization.

## Example

```python
pooled = compressor_from_projected(
    kv, scores, state, metadata, output,
    max_query_len=max_query_len, num_cores=num_cores,
    prev_rows=prev_rows, prev_row_indices=prev_row_indices,
    norm_w=norm.weight, rms_eps=norm.variance_epsilon,
    norm_b=norm.bias if norm.bias_loaded else None,
)
```
