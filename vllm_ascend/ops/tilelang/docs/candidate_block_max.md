# Candidate block scores

## Description

`candidate_block_max` converts dense C1 MQA logits into block scores for
DeepSelect on Ascend 950PR and 950DT. For a row with visible length `L` and
block size `B`, it returns `ceil(L / B)` valid scores. Each block gets its
maximum logit, capped at the largest finite BF16 value. The last visible
block gets `+inf` so TopK retains the causal tail, even when that block is
full. An empty row has a block count of zero.

## Parameters

| Parameter | Direction | Type and layout | Meaning |
| --- | --- | --- | --- |
| `logits` | Input | BF16 `[T, W]`, inner stride 1 | Dense scores for `T` query rows of width `W` |
| `visible` | Input | Contiguous INT32 `[T]` | Visible token count per row, from 0 to `W` |
| `block_size` | Attribute | Integer, 8 or 16 | Tokens per block |
| `scores` | Output | BF16 `[T, S]` | `S` is `ceil(W / B)` rounded up to a multiple of 512 BF16 elements (1024 bytes) |
| `counts` | Output | INT32 `[T]` | Number of initialized scores per row, backed by storage rounded up to four elements |

## Constraints

Both inputs reside on the same NPU and `T > 0`. Only `scores[r, :counts[r]]`
is defined. Vector cores build task records, then use SIMD reductions on
tiles of up to 16,384 logits. With `P = ceil(W / 16384)`, the kernel requires
`T * P < 2^31`. For positive `W`, TileLang allocates `8*T*P + 4 + 32*V`
bytes of launch workspace for task records, the task count and offsets for
`V` vector cores. Available vector-core UB determines the pipeline depth.

The JIT specializes on `(W, B)`. Row count and row strides are dynamic. The
V4.1 DSA custom op uses externally cached variants for ACL Graph capture.

## Origin and Differences

The kernel comes from `candidate_block_max_tl` in DeepSeek DeepInfer's
`deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py` at
revision `a679bb86ce36e883a98a97733492b686e5b9a08e`. The Ascend wrapper
allocates aligned score and count buffers. [Implementation](../candidate_block_max.py)

## Test Cases

The graph replay test checks counts and valid BF16 scores exactly against a
PyTorch reference for both block sizes, including empty rows and full or
partial final blocks.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/tilelang/test_candidate_block_max.py::test_candidate_block_max_graph_replay
```

## Example

With logits increasing from 0 to 31, `visible = 27` and `block_size = 8`,
the four valid scores are `[7, 15, 23, +inf]`.
