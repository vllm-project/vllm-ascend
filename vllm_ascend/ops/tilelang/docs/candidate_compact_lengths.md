# Visible token counts in candidate blocks

## Description

`candidate_compact_lengths` counts the visible tokens covered by a row's
selected blocks. The C1 indexer uses that count to bound sparse MQA TopK on
Ascend 950PR and 950DT. For visible length `L` and block size `B`, a
nonnegative candidate ID `c` contributes `clamp(L - c * B, 0, B)`. The
result is the sum over the candidate list. Padding IDs contribute zero.

## Parameters

| Parameter | Direction | Type and layout | Meaning |
| --- | --- | --- | --- |
| `candidates` | Input | INT32 `[T, N]`, inner stride 1 | Ordered candidate block IDs, padded with `-1` |
| `visible` | Input | Contiguous INT32 `[T]` | Visible token count per query row |
| `block_size` | Attribute | Integer, 8 or 16 | Tokens per block |
| `compact` | Output | Contiguous INT32 `[T]` | Visible token count across the selected blocks in each row |

## Constraints

Both inputs reside on the same NPU, `T > 0` and `1 <= N <= 4096`. Each
candidate entry is counted once. Vector cores process row tiles, stage
candidate IDs in UB at a width rounded up to 64, then sum the contributions
with a SIMD reduction. The wrapper allocates one output value per row.

The JIT specializes on `(N, B)`. Row count and candidate row stride are
dynamic. The V4.1 DSA custom op uses externally cached variants for ACL
Graph capture.

## Origin and Differences

The kernel comes from `get_candidate_compact_lens_tl` in DeepSeek DeepInfer's
`deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py` at
revision `a679bb86ce36e883a98a97733492b686e5b9a08e`. The Ascend wrapper
allocates the output from `visible`. [Implementation](../candidate_compact_lengths.py)

## Test Cases

The graph replay test compares the INT32 output exactly with a masked
PyTorch sum for both block sizes. It changes the visible lengths and candidate
IDs between replays and includes partial blocks and `-1` padding.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/tilelang/test_candidate_compact_lengths.py::test_candidate_compact_lengths_graph_replay
```

## Example

With `visible = 27`, `block_size = 8` and candidates `[0, 3, 4, -1]`,
the blocks contribute `[8, 3, 0, 0]` tokens. The compact length is 11.
