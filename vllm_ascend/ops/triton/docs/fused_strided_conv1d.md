# Packed RecoverSSM decode convolution

## Description

Computes a four-tap FP32 convolution (optional SiLU, BF16 output) directly over
the QKV columns of a packed QKVZ projection for speculative RecoverSSM decode.
One Triton program handles one request and one channel tile.

## Parameters

| Parameter | Direction | Shape and layout |
| --- | --- | --- |
| `qkv` | Input | BF16 `[T, C]`, unit channel stride, view into packed QKVZ |
| `state` | Input/output | BF16 `[slots, history, C]`, unit channel stride |
| `weights` | Input | Contiguous BF16 `[4, C]` |
| `slots`, `starts` | Input | Int32/Int64 cache indices per request and cumulative token offsets |
| `verify_out` | Output | Contiguous BF16 `[1, T, value_heads, head_dim]`; uncovered graph-tail rows are zeroed |
| `window`, `silu` | Attributes | Maximum query length (`1..4`) and SiLU activation toggle |
| Return value | Output | BF16 `[T, C]`; Q, K and V alias its rows |

## Constraints

Requires CANN `extract_slice`/`insert_slice`, bias-free width-4 convolution,
non-interleaved BF16 packed layout, pure speculative RecoverSSM decode, and
`state.size(1) >= 2 + window`. Non-positive slots emit zeros without mutating
state; empty requests leave state intact and clear uncovered graph-tail rows.

## Origin and differences

Ascend-specific kernel that avoids materializing packed QKV/B/A copies and
writes speculative history `[h1, h2, x0..x_{L-1}]` directly for
`compact_conv_state`.

## Test cases

- Single-card NPU: [test_fused_strided_conv1d.py](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_strided_conv1d.py)
- CPU interpreter UT: `tests/ut/ops/test_fused_strided_conv1d.py`
