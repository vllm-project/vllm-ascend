# Packed SFA indexer key normalization

## Description

`normalize_indexer_key(x, norm)` normalizes the K view produced by
`AscendSFAIndexerBackend._project_k`. It reuses the public
`layer_norm_fwd_npu` wrapper; no new Triton kernel is introduced.
The hardware profile enables this integration on A5 only. Other devices retain
the module call. PCP/DCP layouts are allowed because normalization is row-local
and runs before the existing cache gathers.

## Parameters

| Parameter | Direction | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Packed key view `[T, 128]` | BF16 | ND, stride `(160, 1)` |
| `norm` | Input | Registered LayerNorm module, weight and optional bias `[128]` | FP32 affine parameters | Contiguous ND |
| return | Output | Normalized key, same shape as `x` | BF16 | Contiguous ND |

## Constraints

The fast path takes a BF16 `[T, 128]` ND tensor with strides `(160, 1)`,
`T >= 128`, FP32 contiguous ND affine parameters, and epsilon `1e-6`.
Bias may be absent. The registered standard vLLM LayerNorm class is required;
module hooks, custom dispatch, gradients and autocast retain the module call.
Small batches, empty input, other widths, dtypes and layouts also fall back.
The row threshold bounds the initial integration to large batches; it is not
a measured crossover point.

The output is a new contiguous BF16 tensor with the input shape. Neither the
input nor the adjacent indexer-weight columns are modified. The original
LayerNorm `x.to(weight.dtype)` first materializes this non-contiguous view;
the Triton wrapper reads the row stride directly, avoiding that separate copy.
FP32 mean, variance, normalization and affine arithmetic are followed by one
BF16 output store. The existing wrapper also allocates mean/rstd tensors.

## Origin and Differences

This integration uses the existing `layernorm_gated.py` public wrapper, adapted
from Flash Linear Attention, without changing its kernel. The normalization is
`(x - mean(x)) / sqrt(var(x) + eps) * weight + bias`, reduced independently
per row in FP32. The difference is that the indexer calls this wrapper directly
on the packed key view instead of materializing the view during dtype promotion.

## Compilation and performance

The existing kernel uses 64 rows per program and a 128-column tile here.
Rows, columns, row strides and epsilon are already `do_not_specialize` values.
Bias presence and tensor dtypes remain compilation variants. Pointer alignment
can also affect specialization. No new warmup registry is introduced; the
existing wrapper compiles on its first eligible dummy/forward call. First-call
compilation and serving recompilation counts must be checked on NPU, including
graph capture, before merge. No serving-time compilation result is claimed.

Baseline profiling of an A5 GLM-5.3 prefill run shows 330 Slice calls before
LayerNorm, totaling 1.180 ms of device execution (1328/2048 rows).
This is motivation, not a measured speedup. Operator and model accuracy,
latency, and peak-memory comparison against the parent revision remain pending.
The existing A3 small-decode optimization in PR #23797 has a different scope;
this integration targets A5 large batches and reuses the general kernel.

## Test Cases

CPU routing tests: `pytest tests/ut/ops/test_indexer_layernorm.py`.
NPU correctness tests:
`pytest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_indexer_layernorm.py`.

The reference is `LayerNorm.forward_native` (FP32 normalization followed by
BF16 conversion). Tests cover empty/small fallback batches, the 128-row
threshold, a partial 64-row tile, the profiled sizes, optional bias and zero
variance. All elements must satisfy `rtol=atol=2**-6`; the entire packed input
must remain bitwise unchanged. CPU tests do not validate the Triton math.
