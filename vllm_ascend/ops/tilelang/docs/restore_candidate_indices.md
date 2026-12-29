# Restore logical token indices

## Description

`restore_candidate_indices_` rewrites sparse TopK indices in place on
Ascend 950PR and 950DT. For a compact index `i` and block size `B`, it
reads the candidate block ID at slot `i // B` and writes
`block_id * B + i % B`. With `has_offset=True`, it adds the row offset to
each valid result. A negative index, a slot outside the candidate table, or
a negative candidate ID produces `-1`.

## Parameters

| Parameter | Direction | Type and layout | Meaning |
| --- | --- | --- | --- |
| `indices` | Input/output | INT32 `[T, K]`, inner stride 1 | Compact TopK indices on entry, logical token positions on return |
| `candidates` | Input | INT32 `[T, N]`, inner stride 1 | Ordered candidate block IDs, padded with `-1` |
| `offsets` | Input | Contiguous INT32 `[T]` | Required row vector, read only when `has_offset=True` |
| `block_size` | Attribute | Integer, 8 or 16 | Tokens per block |
| `has_offset` | Attribute | Boolean, defaults to `False` | Enables the per-row shift |

## Constraints

All tensors reside on the same NPU, `T > 0` and `1 <= N <= 4096`. The row
strides of `indices` and `candidates` must each be divisible by eight elements.
The caller bounds TopK by the compact length so that positions in a partial
final block are visible. The operator returns `None`.

Vector cores stage candidate IDs and chunks of TopK indices in UB, gather the
block IDs with SIMD, and write the restored positions back to `indices`.
Available UB determines the row tiling and pipeline depth. The JIT specializes
on `(K, N, B, has_offset)`. Row count and both row strides are dynamic. The
V4.1 DSA custom op uses the offset-free variant from the external cache for
ACL Graph capture.

## Origin and Differences

The kernel comes from `restore_candidate_indices_inplace_tl` in DeepSeek
DeepInfer's `deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py`
at revision `a679bb86ce36e883a98a97733492b686e5b9a08e`. The Ascend
wrapper launches it on the indexer's shared TopK output. [Implementation](../restore_candidate_indices.py)

## Test Cases

The graph replay test checks the updated INT32 tensor exactly against a
PyTorch gather for both block sizes with `has_offset=False`. It exercises
negative indices, out-of-range slots, padded candidates and changed block
IDs on replay.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/tilelang/test_restore_candidate_indices.py::test_restore_candidate_indices_graph_replay
```

## Example

With `block_size = 8`, a candidate row starting with `[0, 3, -1]`, and
offsets disabled, compact indices `[8, 1, 10, 16, -1]` become
`[24, 1, 26, -1, -1]`. Index 16 addresses the padded candidate at slot 2.
