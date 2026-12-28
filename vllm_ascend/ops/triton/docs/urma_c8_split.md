# HiSparse URMA and C8 refill partition

## Description

The experimental Ascend 950 decode path splits a group of three followers
between URMA prefetch and fused C8 attention. It is disabled by default.

For compact row i with count c and prefix p, `partition` selects
`min(c, max(0, limit - p))` entries. The kernel records the source ID for
each selected destination and -1 for each remaining destination.
`build_residual` converts mapped attention indices back to dense Hot rows.
It switches all references to a prefetched row to device hits, preserves
the other signed references and rebuilds the bitmap. A single residual
plan serves three followers with separate Host and Hot buffers.

## Parameters

| Parameter | Direction | Description | Type | Shape |
| --- | --- | --- | --- | --- |
| source, destination | In | Compact Host and dense Hot row IDs | int32 | R x 2048 |
| counts | In | Number of compact entries per row | int32 | R |
| capped | Out | Per-row URMA counts | int32 | At least R |
| owner | Scratch | Indexed by dense Hot row | int32 | At least dr |
| hr, dr, limit | Attribute | Host and Hot row bounds and URMA budget per follower | int | Scalar |
| original | In | Signed refill plan and eight bitmap words | int32 | R x 2056 |
| mapped | In | Compacted attention indices with page gaps | int32 | R x 2048 |
| residual | Out | Signed plan and bitmap for each follower | int32 | At least R x 2056 |
| stride, page | Attribute | Attention stride and page size in rows | int | Scalar |

## Constraints

All tensors are contiguous on the same NPU. R is in [1, 1024]. The caller
provides preallocated scratch and outputs. The C8 overlap resolver must
emit one valid compact entry per missing destination. Every signed Host
reference must map to such a destination. Only these entries in the
ownership table are read, and each is overwritten on every replay.
The two kernels run in order on the same producer stream. The plan remains
live through the last follower attention. Host and Hot bounds and the limit
are runtime scalars. Row geometry, lane count, page size and stride may
specialize the JIT kernels.

## Origin and Differences

These kernels extend the Ascend-specific HiSparse C8 resolver and reuse the
[URMA descriptor builder](hisparse.md). The leader keeps its original plan.
The experiment changes neither request routing nor the KV transport protocol.

## Test Cases

Run the Ascend 950 replay test with exact int32 comparisons.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hisparse.py -k urma_c8_split
```

## Example

```python
from vllm_ascend.ops.triton.urma_c8_split import build_residual, partition

selected = partition(src, dst, counts, capped, owner, hr, dr, limit)
tail = build_residual(original, mapped, owner, residual, dr, stride, page)
```
