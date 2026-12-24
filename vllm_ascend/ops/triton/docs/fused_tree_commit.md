# fused_tree_commit

## Description

- **Function**: [`fused_tree_commit`](../spec_decode/tree/tree_commit.py) compacts accepted KV and query rows and advances tree history. Call [TreeCommitCoordinator.commit](../../../worker/v2/tree_spec_manager.py) to launch `_fused_tree_commit_kernel`.
- **Formula**: For accepted child `path[j]`, copy logical KV position `prefix+path[j]` to `prefix+j+1`. Query rows use the request start in place of the prefix. Set the recurrent cursor to `last_accepted_node_id+1`.
- **Algorithm flow**: Translate logical positions through the block table. Gather all accepted sources for each chunk before overwriting any destination. A separate program writes the cursor, accepted path and sampled count.
- **Supported modes**: Ascend NPU, FULL target replay with fused query moves, eager or PIECEWISE execution with separate query moves, and deferred KV updates without a batch.

## Parameters

The coordinator accepts the following arguments. `R` counts requests, `D` is the draft depth, `T` the packed token count and `H` a hidden width.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `idx_mapping` | Input | Batch to request slots | INT32 or INT64 | `[R]` |
| `acceptance` | Input | Paths, counts, endpoints and live flags | `TreeAcceptance` | Path `[R,D]` and three `[R]` vectors |
| `num_rejected` | Input | Rejected token counts for tree row detection | INT32 | `[R]` |
| `input_batch` | Input/Output | Optional offsets, target graph descriptor and positions | `AscendInputBatch` | INT32 `[R+1]` offsets and INT64 `[T]` positions |
| `hidden_states` | Input/Output | Optional eager query rows | BF16 or FP32 | `[T,H]` |
| `aux_hidden_states` | Input/Output | Additional eager query tensors | List of tensors | `[T,H]` per tensor |
| `KV caches`, `graph outputs` | Input/Output | Runner-owned pages and replay tensors | Shared element type for fused moves | Paged KV and dense token rows |
| `State cursor`, `path history`, `sampled history` | Output | Model-owned request buffers | INT32 | Slot vectors and path matrix |

## Constraints

- Use valid request slots, one-based children and `-1` for unused path entries. Requests must own disjoint writable pages and query intervals on one device.
- The kernel block size must divide the logical block size. The kernel skips null blocks, invalid mappings and out-of-bounds moves.
- Use stable replay tensors and a FULL descriptor to fold query moves into the launch. [RecoverSSM commit](tree_recoverssm_commit.md) finishes before advancing its cursor.

## Origin and Differences

- **Origin**: Developed for the V2 MegaTree step after sampling.
- **Differences**: The fused launch handles overlapping in-place moves and saves the accepted endpoint separately from the number of emitted tokens.

## Test Cases

Compare KV, main and auxiliary hidden states, and positions against immutable
CPU snapshots. FULL replay uses budgets 3, 16, 32 and 128. Eager and PIECEWISE
cases use budgets 7 and 16 and check that rejected rows and persistent graph
outputs stay unchanged. All cases check the accepted cursor and path history.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_tree_commit.py
```

## Example

With prefix 7 and path `[2,3]`, the logical KV sources are positions 9 and 10 and the destinations are 8 and 9. The original contents of position 9 must reach position 8 before position 9 is replaced. The next cursor is 4.
