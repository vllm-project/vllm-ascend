# indexed_expert_mv

## Description

- **Function**: Project small batches of Qwen4Exp tokens through selected
  BF16 experts in the order produced by the router.
- **Formula**: For route `r`, compute
  `out[r] = x[r // fan_out] @ weight[ids.flatten()[r]]`.
  An expert ID outside `[0, 256)` gives a zero row.
- **Algorithm flow**: Each program processes an output tile of one route.
  A masked load places a single input vector in the first of 16 matrix
  rows. The program accumulates products in FP32 and stores the first row
  in BF16. The gate/up projection fans one token out to eight routes.
  The down projection reads one activated vector per route.
- **Supported modes**: Atlas A3, TP4 with unquantized, unsharded expert
  IDs and ordinary ND weights. Other hardware profiles retain the existing
  grouped path.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| x | Input | Gate/up `[T, 2048]` or down `[8*T, 128]` | BF16 | ND |
| weight | Input | Gate/up `[256, 2048, 256]` or down `[256, 128, 2048]` | BF16 | ND |
| ids | Input | Top-8 expert IDs `[T, 8]` | int32 or int64 | ND |
| out | Output | New tensor `[8*T, 256]` or `[8*T, 2048]` | BF16 | ND |

## Constraints

All inputs are contiguous and on the same NPU. The caller checks the ND
weight format after loading. Inputs are read-only. The token count T is
between one and four inclusive. Repeated experts occupy separate routes.
The largest weight offset fits in signed 32-bit indexing. The validity
check precedes conversion of 64-bit IDs to offsets.

The wrapper reads only host-side metadata and uses the current stream.
The route count changes the launch grid. Gate/up uses K by N tiles of
512 by 128 for one token and 256 by 256 otherwise. Down uses 128 by 512
for two tokens and 128 by 1024 otherwise. The two ID dtypes and four
tile configurations can produce eight dtype/geometry combinations.
There is no specialization on ID values or separate warmup registration.
Graph capture and replay on A3 require validation for each batch size.

## Origin and Differences

- **Origin**: A model-specific Triton implementation for Qwen4Exp.
- **Differences**: The unquantized AllGather path can skip token sorting
  and grouped matrix multiplications for these small shapes. The caller
  retains native SwiGLU, the shared-expert stream events and the weighted
  token combine with an identity permutation.

## Test Cases

Compare both projections against CPU FP32 matrix products rounded to BF16.
Cover T from one to four, both ID dtypes, duplicate experts, the first and
last expert, negative IDs and out-of-range IDs. Replay a captured gate/up
projection with changed routing IDs for each supported batch size.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_indexed_expert_mv.py
```
