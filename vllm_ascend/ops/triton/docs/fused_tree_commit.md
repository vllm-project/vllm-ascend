# fused_tree_commit

## Description

- **Function**: [`fused_tree_commit`](../spec_decode/tree/tree_commit.py) compacts accepted KV and query rows and advances tree history. Call [AscendKeyValueCommit.commit](../../../worker/v2/spec_decode/tree/commit.py) to launch `_fused_tree_commit_kernel`.
- **Formula**: For accepted child `path[j]`, copy logical KV position `prefix+path[j]` to `prefix+j+1`. Query rows use the request start in place of the prefix. Set the recurrent cursor to `last_accepted_node_id+1`.
- **Algorithm flow**: Translate logical positions through the block table. Gather all accepted sources for each chunk before overwriting any destination. A separate program writes the cursor, accepted path and sampled count.
- **Supported modes**: Ascend NPU, FULL target replay with fused query moves and eager or PIECEWISE execution with separate query moves.

## Parameters

The commit helper uses the following inputs. `R` counts requests, `D` is the draft depth, `T` the packed token count and `H` a hidden width.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `idx_mapping` | Input | Batch to request slots | INT32 or INT64 | `[R]` |
| `spec_tree_path` | Input | Accepted node IDs excluding the root | INT64 | `[R,D]` |
| `num_sampled` | Input | Accepted count including the bonus token | INT32 | `[R]` |
| `cu_num_logits` | Input | Exclusive logit offsets identifying rows with drafts | INT32 | `[R+1]` |
| `query_start_loc`, `positions` | Input/Output | Query offsets and mutable RoPE positions | INT32, INT64 | `[R+1]`, `[T]` |
| `spec_tree_hidden_states` | Input/Output | Target hidden states and auxiliary outputs | BF16 or FP32 | `[T,H]` per tensor |
| `KV caches`, `graph outputs` | Input/Output | Runner-owned pages and replay tensors | Shared element type for fused moves | Paged KV and dense token rows |
| `State cursor`, `path history`, `sampled history` | Output | Model-owned request buffers | INT32 | Slot vectors and path matrix |

## Constraints

- Use valid request slots, one-based children and `-1` for unused path entries. Requests must own disjoint writable pages and query intervals on one device.
- The kernel block size must divide the logical block size. The kernel skips null blocks, invalid mappings and out-of-bounds moves.
- Use stable replay tensors and the current step’s FULL mode to fold query moves into the launch.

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
