# PCP RoPE gather

## Description

- **Function** — Gather rotary cosine and sine rows for DeepSeek V4.1 PCP SWA metadata.
- **Formula** — For each token row `t`, copy `full_cos[positions[t]]` to `cos[t]`
  and `full_sin[positions[t]]` to `sin[t]`.
- **Algorithm flow** — Each program processes a subset of token rows. It loads
  one position per row, reads both source rows using their respective strides,
  and writes to distinct preallocated output views.
- **Supported modes** — The Triton path is selected on Ascend NPU when Triton
  is available and the inputs meet the constraints below.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `positions` | Input | One source position per output row | INT64 | `[N]` |
| `full_cos`, `full_sin` | Input | Precomputed rotary tables | BF16, FP16, or FP32 | `[P, 1, 1, D]` |
| `cos`, `sin` | Output | Preallocated destinations | Same as the sources | `[N, 1, 1, D]` |

## Constraints

- Source rows have unit stride in the last dimension. The two source row
  strides can differ. Output views are contiguous and use disjoint storage.
- All tensors are on the same NPU. Each position is in `[0, P)`, including
  positions supplied for graph padding.
- The wrapper uses two PyTorch gathers below 1024 token rows or when the
  tensor metadata is incompatible with the Triton path. Empty input
  returns without launching an operator.
- Local and global calls use their own output views. The builder owns the
  storage used by graph captures and replays.

## Origin and Differences

- **Origin** — The two `torch.gather(..., out=...)` calls in the Ascend
  DeepSeek V4.1 PCP metadata builder.
- **Differences** — A single Triton launch reads the position once per token
  and writes both results directly to the existing destinations.

## Test Cases

The single-card test compares exact BF16 output against PyTorch for contiguous
and strided tables, the dispatch boundary, repeated positions, and the tail
outside the output view.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_pcp_rope_gather.py
```
