# fused_tree_commit

## Description

- [`fused_tree_commit`](../spec_decode/tree/tree_commit.py) compacts accepted KV and query rows in place. [TreeCommitCoordinator.commit](../../../worker/v2/tree_spec_manager.py) reads the accepted path from the input batch and binds the cache and query tables. The public wrapper validates tensor metadata, builds the grid and launches the kernel.
- For accepted child `child_path[j]`, copy logical KV position `prefix+child_path[j]` to `prefix+j+1`. Query rows use the request start in place of the prefix.
- Translate logical positions through the block table. Gather all accepted sources for each chunk before overwriting any destination.
- Supports FULL target replay, packed GLM eager and PIECEWISE outputs, and separate query moves for other eager layouts on Ascend.

## Parameters

`R` counts requests, `D` is the maximum number of accepted draft nodes, `T` is the packed token count and `H` is a hidden width. The shared tree sampler records the accepted path as `input_batch.spec_tree_path`. The coordinator passes `spec_tree_path[:, 1:]` and `spec_tree_path[:, 0] >= 0` to the kernel as the child path and active mask.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `input_batch.idx_mapping` | Input | Batch to request slots | INT32 or INT64 | `[R]` |
| `input_batch.spec_tree_path` | Input | Accepted node IDs, including root 0 for active rows and `-1` for unused entries | INT32 | `[R,D+1]` |
| `input_batch` | Input/Output | Query offsets, target graph descriptor and query positions | `AscendInputBatch` | INT32 `[R+1]` offsets and INT64 `[T]` positions |
| Step hidden states | Input/Output | Main and auxiliary query rows from the current execution state | BF16 or FP32 | `[T,H]` per tensor |
| `KV caches`, `graph outputs` | Input/Output | Runner-owned pages and replay tensors | Shared element type for fused moves | Paged KV and dense token rows |

## Constraints

- Use valid request slots, one-based children and `-1` for unused path entries. Requests must own disjoint writable pages and query intervals on one device.
- The kernel block size must divide the logical block size. The kernel skips null blocks, invalid mappings and out-of-bounds moves.
- For FULL replay use the stable graph outputs. Eager GLM uses only the current step’s outputs.

GLM DSA presents mixed FP8 keys, scales, packed MLA records and BF16 graph
outputs as row-contiguous 32-bit words. These views preserve the original bits
and strides. The GLM path has no recurrent history or state cursor.
For eligible eager steps one asynchronous host-to-device transfer supplies
the current addresses, row strides and widths. The commit kernel moves
hidden rows and positions alongside KV rows. New eager pointers are never
cached. A non-BF16 output or one that cannot be viewed in aligned 32-bit words
uses the original separate query compaction.

If each packed KV record fits in one 256-word tile, each request gets
one program per KV tensor and a separate range of tiles for each hidden
tensor. A W16 example with 120 KV tensors and seven 6,144-element BF16
outputs uses 120 + 7 × 12 = 204 programs per request. The previous rectangular
grid allocated (120 + 7) × 12 = 1,524, including 1,320 surplus KV tiles.
The W16 device test checks both execution modes with a reordered batch, an
inactive request, overlapping moves and a page crossing at 128.

## Origin and Differences

- **Origin**: Developed for the V2 MegaTree step after sampling.
- **Differences**: The fused launch handles overlapping in-place moves and uses extra tiles only for wide hidden-state rows.

## Test Cases

Compare KV, main and auxiliary hidden states, and positions against immutable
CPU snapshots. Exercise graph outputs and eager outputs with a reordered batch,
an inactive request and overlapping moves across a 128-token page boundary.

```bash
pytest -sv tests/e2e/pull_request/ops/singlecard_ops/triton/test_fused_tree_commit.py
```

## Example

With prefix 7 and batch path `[0,2,3,-1]`, the coordinator marks the request active and passes `[2,3,-1]` to the kernel. The logical KV sources are positions 9 and 10 and the destinations are 8 and 9. The original contents of position 9 must reach position 8 before position 9 is replaced.
