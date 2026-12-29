# Packed RecoverSSM decode convolution

## Description

For each request and channel, compute the four-tap dot product over the previous
three samples and the current input in FP32. Apply SiLU when the layer enables
it and store the result in BF16. One program handles one request and one channel
tile. The packed projection supplies QKV directly through its row stride.

## Parameters

| Parameter | Direction | Shape and layout |
| --- | --- | --- |
| `qkv` | Input | BF16 `[T, C]`, unit channel stride, view into QKVZ |
| `state` | Input/output | BF16 `[slots, history, C]`, unit channel stride |
| `weights` | Input | Contiguous BF16 `[4, C]` |
| `slots`, `starts` | Input | Integer cache indices per request (first column for a matrix) and cumulative token offsets |
| `verify_out` | Output scratch | Contiguous BF16 `[1, T, value_heads, head_dim]`. The convolution clears uncovered graph rows. Verify writes the covered rows. |
| `window`, `silu` | Attributes | Maximum query length (1 through 4) and activation policy |
| Return value | Output | BF16 `[T, C]`; Q, K and V alias its live rows |

## Constraints

Packed, non-interleaved pure speculative RecoverSSM decode requires both CANN
slice intrinsics and a bias-free width-four convolution. Each live slot belongs
to one request. Its accepted history is already compacted. History capacity
must cover two previous samples plus the maximum number of new samples.
Empty requests leave state intact. Nonpositive slots emit zero for covered rows.
The uniform-four specialization uses bulk transfers and masks shortened replay
requests. The mixed specialization handles lengths up to four.

## Origin and differences

The Ascend kernel reads packed rows and writes the speculative history in the
format consumed by `compact_conv_state`. For example, four new samples replace
a slot's first six rows with `[h1, h2, x0, x1, x2, x3]`. Accepting two takes
rows 1 through 3 as the next convolution history.

## Test cases

The [single-card Nightly test](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_strided_conv1d.py)
checks the NPU kernel against an FP32 convolution reference for uniform and
ragged requests, including slot-zero and graph-tail padding.

`tests/ut/ops/test_fused_strided_conv1d.py` runs the uniform, mixed, padded and
commit cases with Triton's CPU interpreter and host equivalents of the two CANN
slice intrinsics.
