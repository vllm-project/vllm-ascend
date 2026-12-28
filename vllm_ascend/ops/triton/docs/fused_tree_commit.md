# fused_tree_commit

## Description

- **Function**: [`fused_tree_commit`](../spec_decode/tree/tree_commit.py) compacts accepted KV and query rows in place. [TreeCommitCoordinator.commit](../../../worker/v2/tree_spec_manager.py) binds the cache and query tables. The public wrapper validates the request shape, builds the grid and launches the kernel.
- **Formula**: For accepted child `path[j]`, copy logical KV position `prefix+path[j]` to `prefix+j+1`. Query rows use the request start in place of the prefix.
- **Algorithm flow**: Translate logical positions through the block table. Gather all accepted sources for each chunk before overwriting any destination.
- **Supported modes**: Ascend NPU, FULL target replay, packed GLM eager and PIECEWISE outputs, separate query moves for other eager layouts, and deferred KV updates without a batch.

## Parameters

The coordinator accepts the following arguments. `R` counts requests, `D` is the draft depth, `T` the packed token count and `H` a hidden width.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `idx_mapping` | Input | Batch to request slots | INT32 or INT64 | `[R]` |
| `acceptance` | Input | Paths, counts, endpoints and live flags | `TreeAcceptance` | Path `[R,D]` and three `[R]` vectors |
| `input_batch` | Input/Output | Optional offsets, target graph descriptor and positions | `AscendInputBatch` | INT32 `[R+1]` offsets and INT64 `[T]` positions |
| `hidden_states` | Input/Output | Optional eager query rows | BF16 or FP32 | `[T,H]` |
| `aux_hidden_states` | Input/Output | Additional eager query tensors | List of tensors | `[T,H]` per tensor |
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
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_tree_commit.py
```

## Example

With prefix 7 and path `[2,3]`, the logical KV sources are positions 9 and 10 and the destinations are 8 and 9. The original contents of position 9 must reach position 8 before position 9 is replaced.
